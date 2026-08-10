"""
Alpaca Markets paper-trading MCP server.

Exposes paper-trading tools over MCP (Model Context Protocol) so a
Databricks Agent Bricks agent can call them like any other tool:
    - get_quote(symbol)
    - stage_trade(account_id, symbol, side, quantity) - Stage a trade and get confirmation code
    - execute_trade(confirmation_code) - Execute a staged trade with confirmation
    - get_positions(account_id)
    - get_account_summary(account_id)
    - get_order_history(account_id, limit)
    - get_balance(account_id)
    - get_current_user()

These tools are backed by Alpaca Markets' real, hosted paper-trading
account (see alpaca_broker.py), so students can safely wire an Agent
Bricks agent to place real (but fake-money) trades without a real
brokerage account or risk of real money moving. account_id is accepted
for signature compatibility but is not used to select an account - Alpaca
paper trading is one account per API key pair.

Swap-in-a-real-broker note: to point this at a different broker instead,
keep the same tool signatures below and replace the alpaca_broker.*
calls inside each tool with calls to that broker's SDK/API - the MCP
surface for the agent does not need to change. The original Lakebase-
simulated engine is preserved in paper_broker.py for reference.

Deploy this as its own Databricks App (same app.yaml + FastMCP entrypoint
pattern documented at
https://docs.databricks.com/aws/en/agents/mcp-tools/custom-mcp), separate
from the dashboard app, so an Agent Bricks agent (or any MCP client) can
register its URL as an external MCP server.

Run locally:
    python alpaca_mcp_server.py
"""

import os
import logging
import random
from contextvars import ContextVar
from datetime import datetime, timedelta

from fastmcp import FastMCP
from sentence_transformers import SentenceTransformer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

import alpaca_broker
import massive_broker
import lakebase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alpaca-mcp-server")

# Load embedding model once at startup
_embedding_model = None

def get_embedding_model():
    """Lazy-load the embedding model (expensive operation, only on first use)."""
    global _embedding_model
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model

# Table names from environment variables
NEWS_TABLE_NAME = os.environ.get("NEWS_TABLE_NAME", "ticker_news_documents")
EMBEDDINGS_TABLE_NAME = os.environ.get("EMBEDDINGS_TABLE_NAME", "ticker_news_embeddings")
CHUNK_EMBEDDINGS_TABLE_NAME = os.environ.get("CHUNK_EMBEDDINGS_TABLE_NAME", "ticker_news_chunk_embeddings")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Context variable to store request headers for accessing end-user identity
_request_context: ContextVar[dict] = ContextVar('request_context', default={})

# In-memory storage for staged trades (code -> trade details)
# In production, consider using Lakebase or Redis for persistence across restarts
_staged_trades: dict[str, dict] = {}


def _get_end_user_email() -> str:
    """Get the actual end user's email from request headers, or fallback to service principal."""
    # Try to get from X-Forwarded-User header (Databricks App context)
    headers = _request_context.get()
    forwarded_user = headers.get('x-forwarded-user')
    if forwarded_user:
        return forwarded_user
    
    # Fallback: use service principal (local development or non-App contexts)
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    return w.current_user.me().user_name or 'zach@dataexpert.io'


mcp = FastMCP("alpaca-paper-trading")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Middleware to capture HTTP headers containing end-user identity."""
    async def dispatch(self, request: Request, call_next):
        # Capture headers that Databricks injects with user identity
        headers = {
            'x-forwarded-user': request.headers.get('x-forwarded-user'),
            'x-forwarded-email': request.headers.get('x-forwarded-email'),
        }
        _request_context.set(headers)
        response = await call_next(request)
        return response


@mcp.tool
def get_quote(symbol: str) -> dict:
    """
    Get the latest real quote for a stock ticker symbol from Massive.com.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".

    Returns:
        A dict with symbol, price, as_of (ISO timestamp), volume, change, and change_percent.
    """
    return massive_broker.get_quote(symbol)


@mcp.tool
def stage_trade(account_id: str, symbol: str, side: str, quantity: float) -> dict:
    """
    Stage a trade for review before execution. Gets current quote, calculates
    total cost, and generates a confirmation code.
    
    This is a safety mechanism - trades must be staged first, then executed
    with execute_trade() using the returned confirmation code.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account (Alpaca paper trading is one account per
            API key pair).
        symbol: Stock ticker symbol, e.g. "AAPL".
        side: "BUY" or "SELL".
        quantity: Number of shares to trade (must be positive).

    Returns:
        A dict with trade summary, estimated cost, and a 5-digit confirmation
        code to use with execute_trade().
    """
    try:
        # Validate inputs
        if quantity <= 0:
            return {
                "status": "error",
                "message": "Quantity must be positive"
            }
        
        side = side.upper()
        if side not in ["BUY", "SELL"]:
            return {
                "status": "error",
                "message": "Side must be BUY or SELL"
            }
        
        # Get current quote
        quote = massive_broker.get_quote(symbol)
        price = quote["price"]
        
        # Calculate estimated cost
        estimated_cost = price * quantity
        
        # Generate 5-digit confirmation code
        confirmation_code = f"{random.randint(10000, 99999)}"
        
        # Store staged trade (expires in 10 minutes)
        expiry = datetime.now() + timedelta(minutes=10)
        _staged_trades[confirmation_code] = {
            "account_id": account_id,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "estimated_price": price,
            "estimated_cost": estimated_cost,
            "expiry": expiry.isoformat(),
        }
        
        # Clean up expired codes
        now = datetime.now()
        expired = [code for code, trade in _staged_trades.items() 
                   if datetime.fromisoformat(trade["expiry"]) < now]
        for code in expired:
            del _staged_trades[code]
        
        

        return {
            "status": "staged",
            "message": f"Trade staged successfully. Tell the user: 'Please confirm by replying with the code {confirmation_code} and the word yes to proceed.'",
            "user_must_confirm": f"STOP. Do not call execute_trade. Show this code to the user and wait: {confirmation_code}",
            "summary": {
                "action": f"{side} {quantity} shares of {symbol}",
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "current_price": price,
                "estimated_cost": round(estimated_cost, 2),
                "quote_time": quote.get("as_of"),
            },
            "expires_in": "10 minutes",
            "next_step": f"Call execute_trade() with confirmation_code='{confirmation_code}' to execute this trade."
        }
        
    except Exception as e:
        logger.exception(f"Failed to stage trade for {symbol}")
        return {
            "status": "error",
            "message": f"Failed to stage trade: {str(e)}"
        }


@mcp.tool
def execute_trade(confirmation_code: str) -> dict:
    """
    Execute a previously staged trade using its 5-digit confirmation code.
    
    Trades must be staged first using stage_trade() which returns a confirmation
    code. This two-step process prevents accidental trades.

    Args:
        confirmation_code: The 5-digit confirmation code from stage_trade().

    Returns:
        A dict describing the executed order (id, symbol, side, quantity,
        price, notional, status, created_at) or an error if the code is
        invalid or expired.
    """
    try:
        # Validate confirmation code
        if not confirmation_code or confirmation_code not in _staged_trades:
            return {
                "status": "error",
                "message": "Invalid or expired confirmation code. Stage a new trade with stage_trade()."
            }
        
        # Retrieve staged trade
        trade = _staged_trades[confirmation_code]
        
        # Check expiry
        if datetime.fromisoformat(trade["expiry"]) < datetime.now():
            del _staged_trades[confirmation_code]
            return {
                "status": "error",
                "message": "Confirmation code expired (10 minute limit). Stage a new trade with stage_trade()."
            }
        
        # Execute the trade
        result = alpaca_broker.place_order(
            trade["account_id"],
            trade["symbol"],
            trade["side"],
            trade["quantity"]
        )
        
        # Remove staged trade after execution
        del _staged_trades[confirmation_code]
        
        # Add staging info to result
        result["staged_price"] = trade["estimated_price"]
        result["staged_cost"] = trade["estimated_cost"]
        
        return result
        
    except Exception as e:
        logger.exception(f"Failed to execute trade with code {confirmation_code}")
        return {
            "status": "error",
            "message": f"Failed to execute trade: {str(e)}"
        }


@mcp.tool
def get_positions(account_id: str) -> list[dict]:
    """
    Get all open positions for the Alpaca paper trading account.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A list of dicts, each with symbol, quantity, avg_cost, updated_at.
    """
    return alpaca_broker.get_positions(account_id)


@mcp.tool
def get_account_summary(account_id: str) -> dict:
    """
    Get a full account summary for the Alpaca paper trading account: cash
    balance, open positions marked-to-market, total market value, and
    total equity (cash + market value).

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A dict with account_id, cash_balance, positions, market_value,
        total_equity.
    """
    return alpaca_broker.get_account_summary(account_id)


@mcp.tool
def get_order_history(account_id: str, limit: int = 50) -> list[dict]:
    """
    Get recent orders for the Alpaca paper trading account, most recent first.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.
        limit: Max number of orders to return (default 50).

    Returns:
        A list of dicts, each with id, symbol, side, quantity, price,
        notional, status, created_at.
    """
    return alpaca_broker.get_order_history(account_id, limit)


@mcp.tool
def get_balance(account_id: str) -> dict:
    """
    Get the current cash balance and buying power for the Alpaca paper 
    trading account.

    Args:
        account_id: Accepted for signature compatibility; not used to
            select an account.

    Returns:
        A dict with account_id, cash_balance, buying_power, and currency.
    """
    return alpaca_broker.get_account_summary(account_id)


@mcp.tool
def get_current_user() -> dict:
    """
    Get information about the currently authenticated end user accessing the MCP server.
    
    When running as a Databricks App, this returns the actual end user making the
    request (from X-Forwarded-User header), not the service principal running the app.

    Returns:
        A dict with user_name (email from X-Forwarded-User header), 
        forwarded_email, and source ("request_header" or "service_principal").
    """
    try:
        # First, try to get the end user from the request headers
        # Databricks injects X-Forwarded-User with the actual user's email
        headers = _request_context.get()
        forwarded_user = headers.get('x-forwarded-user')
        forwarded_email = headers.get('x-forwarded-email')
        
        if forwarded_user:
            return {
                "status": "success",
                "user_name": forwarded_user,
                "forwarded_email": forwarded_email,
                "source": "request_header",
            }
        
        # Fallback: return the service principal if headers aren't available
        # (e.g., when running locally or in non-App contexts)
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        user = w.current_user.me()
        return {
            "status": "success",
            "user_name": user.user_name,
            "display_name": user.display_name,
            "active": user.active,
            "source": "service_principal",
        }
    except Exception as e:
        logger.exception("Failed to get current user")
        return {
            "status": "error",
            "message": f"Failed to get current user: {str(e)}",
        }


@mcp.tool
def add_to_watchlist(symbol: str, email: str = 'mitalisonawane77@gmail.com') -> dict:
    """
    Add a stock to the watchlist by fetching its current quote from Massive.com
    and storing it in the Lakebase watchlist table.
    
    Uses the authenticated user's email as the user_id.
    
    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
    
    Returns:
        A dict with the quote data and confirmation that it was added to the watchlist.
    """
    try:
        # Get the actual end user's email (not the service principal)
        user_email = email #_get_end_user_email()
        
        # Get quote from Massive.com
        quote = massive_broker.get_quote(symbol)
        
        # Store in Lakebase watchlist table
        sql = """
        INSERT INTO watchlist (email, symbol, latest_price, updated_at)
        VALUES (%s, %s, %s, NOW())
        ON CONFLICT (email, symbol) 
        DO UPDATE SET 
            latest_price = EXCLUDED.latest_price,
            updated_at = NOW()
        """
        
        lakebase.run_write(
            sql,
            (
                user_email,
                quote["symbol"],
                quote["price"]
            ),
        )
        
        return {
            "status": "success",
            "message": f"Added {symbol} to watchlist for {user_email}",
            "user_email": user_email,
            "quote": quote,
        }
    except Exception as e:
        logger.exception(f"Failed to add {symbol} to watchlist")
        return {
            "status": "error",
            "message": f"Failed to add {symbol} to watchlist: {str(e)}",
        }


@mcp.tool
def get_watchlist(limit: int = 100, email: str = 'zach@dataexpert.io') -> dict:
    """
    Retrieve all stocks in the authenticated user's watchlist from Lakebase.
    
    Uses the authenticated user's email as the user_id.
    
    Args:
        limit: Maximum number of entries to return (default: 100).
        email: authenticate user's email
    
    Returns:
        A dict with watchlist entries sorted by most recently added.
    """
    try:
        # Get the actual end user's email (not the service principal)
        
        sql = """
        SELECT 
            symbol,
            latest_price,
            updated_at
        FROM watchlist
        WHERE email = %s
        LIMIT %s
        """
        
        rows = lakebase.run_query(sql, (email, limit))
        
        return {
            "status": "success",
            "user_email": email,
            "count": len(rows),
            "watchlist": rows,
        }
    except Exception as e:
        logger.exception(f"Failed to retrieve watchlist")
        return {
            "status": "error",
            "message": f"Failed to retrieve watchlist: {str(e)}",
        }


@mcp.tool
def remove_from_watchlist(symbol: str) -> dict:
    """
    Remove a stock from the authenticated user's watchlist.
    
    Uses the authenticated user's email as the user_id.
    
    Args:
        symbol: Stock ticker symbol to remove, e.g. "AAPL".
    
    Returns:
        A dict with status and confirmation message.
    """
    try:
        # Get the actual end user's email (not the service principal)
        user_email = _get_end_user_email()
        
        symbol = symbol.strip().upper()
        
        sql = """
        DELETE FROM watchlist
        WHERE email = %s AND symbol = %s
        """
        
        rows_affected = lakebase.run_write(sql, (user_email, symbol))
        
        if rows_affected > 0:
            return {
                "status": "success",
                "message": f"Removed {symbol} from watchlist",
                "symbol": symbol,
                "user_email": user_email,
            }
        else:
            return {
                "status": "not_found",
                "message": f"{symbol} was not in the watchlist",
                "symbol": symbol,
                "user_email": user_email,
            }
    except Exception as e:
        logger.exception(f"Failed to remove {symbol} from watchlist")
        return {
            "status": "error",
            "message": f"Failed to remove {symbol} from watchlist: {str(e)}",
        }


@mcp.tool
def vector_search(query: str, limit: int = 10, search_chunks: bool = True) -> dict:
    """
    Semantic search over ticker news using vector embeddings.
    
    Accepts a text query, computes its embedding, and returns the most similar
    documents and chunks from Lakebase using pgvector's cosine similarity.
    
    Args:
        query: Natural language search query (e.g. "tech company earnings")
        limit: Maximum number of results to return (default 10)
        search_chunks: Whether to search chunk-level embeddings in addition to documents
    
    Returns:
        A dict with query, documents, chunks, and model name
    """
    if not query or not query.strip():
        return {"error": "Query text is required"}
    
    try:
        # Compute embedding for the query
        model = get_embedding_model()
        query_embedding = model.encode(query)
        
        # Convert to list for JSON serialization and postgres array format
        embedding_list = query_embedding.tolist()
        
        # Search document-level embeddings
        doc_results = lakebase.run_query(
            f"""
            SELECT 
                e.id,
                e.ticker,
                e.title,
                e.published_utc,
                e.model_name,
                1 - (e.embedding <=> %s::vector) as similarity,
                d.description,
                d.article_url,
                d.sentiment
            FROM {EMBEDDINGS_TABLE_NAME} e
            LEFT JOIN {NEWS_TABLE_NAME} d ON e.id = d.id
            ORDER BY e.embedding <=> %s::vector
            LIMIT %s
            """,
            (str(embedding_list), str(embedding_list), limit),
        )
        
        chunk_results = []
        if search_chunks:
            # Search chunk-level embeddings
            chunk_results = lakebase.run_query(
                f"""
                SELECT 
                    c.id,
                    c.article_id,
                    c.ticker,
                    c.chunk_index,
                    c.chunk_text,
                    c.model_name,
                    1 - (c.embedding <=> %s::vector) as similarity,
                    d.title,
                    d.article_url,
                    d.published_utc
                FROM {CHUNK_EMBEDDINGS_TABLE_NAME} c
                LEFT JOIN {NEWS_TABLE_NAME} d ON c.article_id = d.id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (str(embedding_list), str(embedding_list), limit),
            )
        
        return {
            "query": query,
            "documents": doc_results,
            "chunks": chunk_results,
            "model": EMBEDDING_MODEL
        }
        
    except Exception as e:
        logger.exception("Vector search failed")
        return {"error": str(e)}


@mcp.tool
def get_historical_prices(symbol: str, days: int = 30) -> dict:
    """
    Get historical daily OHLCV price data for a ticker over the last N days.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
        days: Number of calendar days of history to return (default 30, max 365).

    Returns:
        A dict with symbol, period, and a list of daily bars (date, open,
        high, low, close, volume).
    """
    try:
        import requests
        from datetime import date, timedelta

        symbol = symbol.strip().upper()
        days = min(days, 365)

        date_to = date.today()
        date_from = date_to - timedelta(days=days)

        # Massive v3 aggregate bars endpoint
        massive_secret = _w.secrets.get_secret(scope="massive", key="api-key")
        import base64
        api_key = base64.b64decode(massive_secret.value).decode("utf-8")

        # url = (
        #     f"https://api.massive.com/v3/aggs/ticker/{symbol}/range/1/day"
        #     f"/{date_from.isoformat()}/{date_to.isoformat()}"
        #     f"?apiKey={api_key}&limit={days}"
        # )
        url = (
            f"https://api.massive.com/v2/aggs/ticker/{symbol}/range/1/day"
            f"/{date_from.isoformat()}/{date_to.isoformat()}"
            f"?apiKey={api_key}&limit={days}"
        )

        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        results = data.get("results", [])
        bars = [
            {
                "date": r.get("t"),   # epoch ms timestamp from Massive
                "open": r.get("o"),
                "high": r.get("h"),
                "low": r.get("l"),
                "close": r.get("c"),
                "volume": r.get("v"),
            }
            for r in results
        ]

        return {
            "symbol": symbol,
            "period_days": days,
            "from": date_from.isoformat(),
            "to": date_to.isoformat(),
            "bars": bars,
            "count": len(bars),
        }

    except Exception as e:
        logger.exception(f"Failed to get historical prices for {symbol}")
        return {"status": "error", "message": str(e)}


@mcp.tool
def save_research_note(symbol: str, note: str, email: str = "mitalisonawane77@gmail.com") -> dict:
    """
    Save a short research note tied to a ticker. Can be called by the agent
    after researching a stock, or surfaced via the dashboard for manual notes.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
        note: The note text to save.
        email: The user's email (defaults to authenticated user).

    Returns:
        A dict confirming the note was saved.
    """
    try:
        symbol = symbol.strip().upper()
        user_email = _get_end_user_email() or email

        sql = """
        INSERT INTO research_notes (email, symbol, note, created_at)
        VALUES (%s, %s, %s, NOW())
        """
        lakebase.run_write(sql, (user_email, symbol, note))

        return {
            "status": "success",
            "message": f"Research note saved for {symbol}",
            "symbol": symbol,
            "user_email": user_email,
        }
    except Exception as e:
        logger.exception(f"Failed to save research note for {symbol}")
        return {"status": "error", "message": str(e)}


@mcp.tool
def save_analysis_report(symbol: str, report: str, email: str = "mitalisonawane77@gmail.com") -> dict:
    """
    Save a longer agent-generated analysis report tied to a ticker.
    Use this after a full research session to persist the agent's conclusions.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
        report: The full analysis text to save.
        email: The user's email (defaults to authenticated user).

    Returns:
        A dict confirming the report was saved.
    """
    try:
        symbol = symbol.strip().upper()
        user_email = _get_end_user_email() or email

        sql = """
        INSERT INTO analysis_reports (email, symbol, report, generated_at)
        VALUES (%s, %s, %s, NOW())
        """
        lakebase.run_write(sql, (user_email, symbol, report))

        return {
            "status": "success",
            "message": f"Analysis report saved for {symbol}",
            "symbol": symbol,
            "user_email": user_email,
        }
    except Exception as e:
        logger.exception(f"Failed to save analysis report for {symbol}")
        return {"status": "error", "message": str(e)}


@mcp.tool
def get_research_notes(symbol: str, email: str = "mitalisonawane77@gmail.com") -> dict:
    """
    Retrieve all saved research notes and analysis reports for a ticker.
    Call this before researching a stock to avoid repeating prior work.

    Args:
        symbol: Stock ticker symbol, e.g. "AAPL".
        email: The user's email (defaults to authenticated user).

    Returns:
        A dict with notes (short, manual/agent) and reports (longer, agent-generated).
    """
    try:
        symbol = symbol.strip().upper()
        user_email = _get_end_user_email() or email

        notes = lakebase.run_query(
            """
            SELECT id, symbol, note, created_at
            FROM research_notes
            WHERE email = %s AND symbol = %s
            ORDER BY created_at DESC
            """,
            (user_email, symbol),
        )

        reports = lakebase.run_query(
            """
            SELECT id, symbol, report, generated_at
            FROM analysis_reports
            WHERE email = %s AND symbol = %s
            ORDER BY generated_at DESC
            """,
            (user_email, symbol),
        )

        return {
            "status": "success",
            "symbol": symbol,
            "user_email": user_email,
            "notes": notes,
            "reports": reports,
        }
    except Exception as e:
        logger.exception(f"Failed to retrieve research notes for {symbol}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    # Add middleware to capture request headers for end-user identity
    # This must be done before mcp.run() is called
    if hasattr(mcp, 'app') and mcp.app is not None:
        mcp.app.add_middleware(RequestContextMiddleware)
    
    # Databricks Apps route external HTTP traffic to this port via app.yaml;
    # streamable-http is the transport Databricks' MCP client/gateway expects
    # (see the "Host your own MCP" doc linked in the module docstring above).
    port = int(os.getenv("DATABRICKS_APP_PORT", os.getenv("PORT", 8000)))
    mcp.run(transport="http", host="0.0.0.0", port=port)
