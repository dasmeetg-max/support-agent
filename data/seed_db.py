import os
from datetime import date, timedelta
from pathlib import Path
import psycopg
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DATABASE_URI = os.getenv("DATABASE_URI")
POLICY_DIR = Path(__file__).parent / "policies"

TODAY = date.today()


def chunk_markdown(text: str, category: str) -> list[dict]:
    """Splits a policy Markdown file into section-level chunks with category metadata."""
    sections = [s.strip() for s in text.split("\n## ") if s.strip()]
    chunks = []
    for idx, sec in enumerate(sections):
        content = sec if idx == 0 else f"## {sec}"
        chunks.append({
            "category": category,
            "chunk_index": idx,
            "content": content,
        })
    return chunks


def seed_database():
    if not DATABASE_URI:
        raise ValueError("DATABASE_URI is missing in .env")

    print("Generating policy embeddings via Gemini...")
    embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    all_chunks = []
    for md_file in sorted(POLICY_DIR.glob("*.md")):
        category = md_file.stem  # electronics, fashion, large_appliances, daily_utilities
        raw_text = md_file.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(raw_text, category))

    vectors = embedder.embed_documents([c["content"] for c in all_chunks])
    embedding_dim = len(vectors[0])
    print(f"Generated {len(vectors)} policy chunks (dimension={embedding_dim}).")

    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            # 1. Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # 2. Drop existing tables for clean repeatable seeding
            cur.execute("""
                DROP TABLE IF EXISTS support_audit_log CASCADE;
                DROP TABLE IF EXISTS order_items CASCADE;
                DROP TABLE IF EXISTS orders CASCADE;
                DROP TABLE IF EXISTS customers CASCADE;
                DROP TABLE IF EXISTS policy_chunks CASCADE;
            """)

            # 3. Create Relational Tables
            cur.execute("""
                CREATE TABLE customers (
                    customer_id VARCHAR(20) PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    email VARCHAR(120) NOT NULL,
                    city VARCHAR(60) NOT NULL,
                    tier VARCHAR(20) NOT NULL CHECK (tier IN ('Standard', 'Plus')),
                    account_age_days INT NOT NULL,
                    return_abuse_flag BOOLEAN NOT NULL DEFAULT FALSE
                );

                CREATE TABLE orders (
                    order_id VARCHAR(20) PRIMARY KEY,
                    customer_id VARCHAR(20) REFERENCES customers(customer_id),
                    order_date DATE NOT NULL,
                    payment_method VARCHAR(30) NOT NULL,
                    open_box_verified BOOLEAN NOT NULL DEFAULT FALSE
                );

                CREATE TABLE order_items (
                    item_id VARCHAR(20) PRIMARY KEY,
                    order_id VARCHAR(20) REFERENCES orders(order_id),
                    product_name VARCHAR(150) NOT NULL,
                    category VARCHAR(40) NOT NULL,
                    price_inr NUMERIC(10, 2) NOT NULL,
                    delivery_date DATE NOT NULL,
                    status VARCHAR(40) NOT NULL,
                    is_returnable BOOLEAN NOT NULL DEFAULT TRUE  -- FALSE for hygiene items (socks, innerwear...)
                );

                CREATE TABLE support_audit_log (
                    action_id SERIAL PRIMARY KEY,
                    order_id VARCHAR(20) NOT NULL,
                    item_id VARCHAR(20),
                    action_type VARCHAR(50) NOT NULL,
                    amount_inr NUMERIC(10, 2) DEFAULT 0,
                    notes TEXT,
                    approved_by VARCHAR(50) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 4. Create pgvector Policy Table
            cur.execute(f"""
                CREATE TABLE policy_chunks (
                    id SERIAL PRIMARY KEY,
                    category VARCHAR(40) NOT NULL,
                    chunk_index INT NOT NULL,
                    content TEXT NOT NULL,
                    embedding VECTOR({embedding_dim})
                );
            """)

            # 5. Seed Realistic Customers
            customers = [
                ("CUST-101", "Aarav Sharma", "aarav.sharma@example.in", "Bengaluru", "Plus", 820, False),
                ("CUST-102", "Priya Nair", "priya.nair@example.in", "Mumbai", "Standard", 210, False),
                ("CUST-103", "Rohan Verma", "rohan.verma@example.in", "Delhi", "Standard", 95, True),
                ("CUST-104", "Meera Iyer", "meera.iyer@example.in", "Chennai", "Plus", 1240, False),
                ("CUST-105", "Kabir Singh", "kabir.singh@example.in", "Pune", "Standard", 400, False),
            ]
            cur.executemany(
                "INSERT INTO customers VALUES (%s, %s, %s, %s, %s, %s, %s);",
                customers,
            )

            # 6. Seed Realistic Orders
            orders = [
                # Mixed-category order delivered 3 days ago (Plus member)
                ("ORD-5001", "CUST-101", TODAY - timedelta(days=5), "UPI", False),
                # Smartphone delivered 9 days ago (Standard member -> 7-day window expired!)
                ("ORD-5002", "CUST-102", TODAY - timedelta(days=11), "Credit Card", True),
                # Fashion order from a return-abuse flagged account delivered 4 days ago
                ("ORD-5003", "CUST-103", TODAY - timedelta(days=6), "COD", False),
                # Large appliance (Washing Machine) delivered 2 days ago with cooling/drain fault
                ("ORD-5004", "CUST-104", TODAY - timedelta(days=4), "UPI", True),
                # Utility item delivered yesterday -> still inside the 48h claim window, under Rs.1,000
                ("ORD-5005", "CUST-105", TODAY - timedelta(days=2), "UPI", False),
                # Three utility items for Kabir -> tests the ₹2,000 daily auto-refund limit (3 x ₹900)
                ("ORD-5006", "CUST-105", TODAY - timedelta(days=2), "UPI", False),
                # Utility item for Rohan (abuse-flagged) -> valid claim, but must go to a human
                ("ORD-5007", "CUST-103", TODAY - timedelta(days=2), "COD", False),
            ]
            cur.executemany(
                "INSERT INTO orders VALUES (%s, %s, %s, %s, %s);",
                orders,
            )

            # 7. Seed Order Items (Mixed Carts & Edge Cases)
            items = [
                # ORD-5001: 3 categories in 1 order!
                ("ITEM-901", "ORD-5001", "FabIndia Cotton Kurta (L)", "fashion", 1499.00, TODAY - timedelta(days=3), "Delivered", True),
                ("ITEM-902", "ORD-5001", "boAt Nirvana ANC Earbuds", "electronics", 2499.00, TODAY - timedelta(days=3), "Delivered", True),
                ("ITEM-903", "ORD-5001", "Surf Excel Matic Liquid 2L", "daily_utilities", 440.00, TODAY - timedelta(days=3), "Delivered", True),

                # ORD-5002: Expired electronics window
                ("ITEM-904", "ORD-5002", "OnePlus Nord CE4 5G (8GB/128GB)", "electronics", 24999.00, TODAY - timedelta(days=9), "Delivered", True),

                # ORD-5003: Flagged user fashion return + hygiene item
                ("ITEM-905", "ORD-5003", "Puma Running Shoes (UK 9)", "fashion", 3299.00, TODAY - timedelta(days=4), "Delivered", True),
                ("ITEM-906", "ORD-5003", "Jockey Cotton Socks (Pack of 3)", "fashion", 399.00, TODAY - timedelta(days=4), "Delivered", False),

                # ORD-5004: Large appliance needing technician visit
                ("ITEM-907", "ORD-5004", "LG 7kg Front Load Washing Machine", "large_appliances", 28990.00, TODAY - timedelta(days=2), "Delivered", True),

                # ORD-5005: The "happy path" for instant utility refunds (valid claim, low value)
                ("ITEM-908", "ORD-5005", "Vim Dishwash Liquid 750ml", "daily_utilities", 349.00, TODAY - timedelta(days=1), "Delivered", True),

                # ORD-5006: daily auto-refund limit test (each item under ₹1,000, together over ₹2,000)
                ("ITEM-909", "ORD-5006", "Ariel Matic Liquid 3.2L", "daily_utilities", 900.00, TODAY - timedelta(days=1), "Delivered", True),
                ("ITEM-910", "ORD-5006", "Dettol Disinfectant 2L", "daily_utilities", 900.00, TODAY - timedelta(days=1), "Delivered", True),
                ("ITEM-911", "ORD-5006", "Comfort Fabric Conditioner 3L", "daily_utilities", 900.00, TODAY - timedelta(days=1), "Delivered", True),

                # ORD-5007: abuse-flagged customer with a valid small utility claim
                ("ITEM-912", "ORD-5007", "Harpic Toilet Cleaner 1L", "daily_utilities", 250.00, TODAY - timedelta(days=1), "Delivered", True),
            ]
            cur.executemany(
                "INSERT INTO order_items VALUES (%s, %s, %s, %s, %s, %s, %s, %s);",
                items,
            )

            # 8. Insert Embedded Policy Chunks
            for chunk, vec in zip(all_chunks, vectors):
                vec_str = "[" + ",".join(str(x) for x in vec) + "]"
                cur.execute(
                    """
                    INSERT INTO policy_chunks (category, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s::vector);
                    """,
                    (chunk["category"], chunk["chunk_index"], chunk["content"], vec_str),
                )

    print("Database seeded successfully with customers, mixed-cart orders, and pgvector policy chunks!")


if __name__ == "__main__":
    seed_database()