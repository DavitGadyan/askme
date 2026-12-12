"""Generate a realistic small-business demo dataset (a fictional outdoor-gear shop, 'Pinecone Outfitters')."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PRODUCTS = [
    # sku, name, category, unit_cost, price
    ("TNT-2P", "Trail Tent 2P", "Tents", 95.0, 189.0),
    ("TNT-4P", "Family Tent 4P", "Tents", 160.0, 319.0),
    ("SLB-20", "Sleeping Bag 20F", "Sleeping", 42.0, 89.0),
    ("SLB-0", "Winter Bag 0F", "Sleeping", 88.0, 179.0),
    ("PAD-UL", "Ultralight Pad", "Sleeping", 28.0, 64.0),
    ("BPK-45", "Backpack 45L", "Packs", 55.0, 129.0),
    ("BPK-65", "Backpack 65L", "Packs", 78.0, 169.0),
    ("STV-01", "Camp Stove", "Cooking", 22.0, 49.0),
    ("CKS-01", "Cook Set", "Cooking", 18.0, 39.0),
    ("HLP-300", "Headlamp 300lm", "Accessories", 9.0, 24.0),
    ("FLT-01", "Water Filter", "Accessories", 16.0, 39.0),
    ("JKT-RN", "Rain Jacket", "Apparel", 48.0, 119.0),
    ("JKT-DN", "Down Jacket", "Apparel", 85.0, 199.0),
    ("BTS-HK", "Hiking Boots", "Footwear", 70.0, 159.0),
]
REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Store", "Online", "Wholesale"]
FIRST = ["Ana", "Ben", "Chloe", "David", "Elena", "Farid", "Grace", "Hugo", "Irina", "Jon", "Kate", "Liam", "Mia",
         "Nina", "Omar", "Paula", "Quinn", "Ravi", "Sara", "Tom", "Uma", "Victor", "Wen", "Xavi", "Yara", "Zoe"]
LAST = ["Smith", "Garcia", "Chen", "Petrosyan", "Novak", "Kim", "Brown", "Rossi", "Silva", "Ivanov", "Khan", "Lee"]
EXPENSE_CATS = [("Rent", 4200, 0), ("Payroll", 18500, 1500), ("Marketing", 2500, 1200), ("Utilities", 650, 150),
                ("Software", 420, 60), ("Shipping", 1800, 700), ("Insurance", 380, 0)]


def generate(out: Path, seed: int = 7, start: date | None = None, months: int = 24) -> list[Path]:
    """Two years of data ending today (start defaults to the first of the month, `months` ago)."""
    rnd = random.Random(seed)
    if start is None:
        t = date.today()
        y, m = divmod(t.year * 12 + t.month - 1 - months, 12)
        start = date(y, m + 1, 1)
    out.mkdir(parents=True, exist_ok=True)

    customers = []
    for i in range(1, 241):
        fn, ln = rnd.choice(FIRST), rnd.choice(LAST)
        customers.append({
            "Customer ID": f"C{i:04d}",
            "Name": f"{fn} {ln}",
            "Email": f"{fn.lower()}.{ln.lower()}{i}@example.com",
            "Region": rnd.choice(REGIONS),
            "Segment": rnd.choices(["Retail", "Club", "Business"], [0.7, 0.2, 0.1])[0],
            "Signup Date": (start - timedelta(days=rnd.randint(0, 900))).isoformat(),
        })
    cust_df = pd.DataFrame(customers)

    end = min(start + timedelta(days=int(months * 30.44)), date.today() + timedelta(days=1))
    orders = []
    oid = 10000
    d = start
    while d < end:
        season = 1.0 + 0.6 * (d.month in (5, 6, 7, 8)) + 0.4 * (d.month in (11, 12)) + 0.15 * ((d - start).days / 365)
        for _ in range(rnd.randint(2, 7) if rnd.random() < season / 2 else rnd.randint(0, 3)):
            oid += 1
            c = rnd.choice(customers)
            sku, name, cat, cost, price = rnd.choice(PRODUCTS)
            if cat == "Apparel" and d.month in (5, 6, 7):
                price *= 0.85
            qty = rnd.choices([1, 2, 3, 5, 10], [0.6, 0.2, 0.1, 0.06, 0.04])[0]
            if c["Segment"] == "Business":
                qty *= 3
            disc = rnd.choice([0, 0, 0, 0.05, 0.1])
            orders.append({
                "Order ID": oid, "Order Date": d, "Customer ID": c["Customer ID"], "SKU": sku, "Product": name,
                "Category": cat, "Channel": rnd.choices(CHANNELS, [0.5, 0.4, 0.1])[0], "Region": c["Region"],
                "Quantity": qty, "Unit Price": round(price, 2), "Discount": disc,
                "Total": round(qty * price * (1 - disc), 2),
            })
        d += timedelta(days=1)
    orders_df = pd.DataFrame(orders)

    products_df = pd.DataFrame(PRODUCTS, columns=["SKU", "Product", "Category", "Unit Cost", "List Price"])
    sales_xlsx = out / "sales.xlsx"
    with pd.ExcelWriter(sales_xlsx) as xw:
        # a title row above the header, like many real-world workbooks
        pd.DataFrame([["Pinecone Outfitters order export"]]).to_excel(xw, sheet_name="Orders", index=False,
                                                                      header=False)
        orders_df.to_excel(xw, sheet_name="Orders", index=False, startrow=2)
        products_df.to_excel(xw, sheet_name="Products", index=False)

    cust_csv = out / "customers.csv"
    cust_df.to_csv(cust_csv, index=False)

    inv = out / "inventory.sqlite"
    inv.unlink(missing_ok=True)
    con = sqlite3.connect(inv)
    con.execute("CREATE TABLE warehouses (warehouse_id INTEGER PRIMARY KEY, city TEXT, region TEXT)")
    con.executemany("INSERT INTO warehouses VALUES (?,?,?)",
                    [(1, "Portland", "North"), (2, "Austin", "South"), (3, "Boston", "East"), (4, "Denver", "West")])
    con.execute("CREATE TABLE stock_levels (sku TEXT, warehouse_id INTEGER, on_hand INTEGER, reorder_point INTEGER,"
                " updated_at TEXT)")
    rows = []
    for sku, *_ in PRODUCTS:
        for w in range(1, 5):
            rows.append((sku, w, rnd.randint(0, 120), rnd.choice([10, 15, 20, 25]), end.isoformat()))
    con.executemany("INSERT INTO stock_levels VALUES (?,?,?,?,?)", rows)
    con.commit()
    con.close()

    expenses = []
    m = start
    while m < end:
        for cat, base, jitter in EXPENSE_CATS:
            expenses.append({"month": m.strftime("%Y-%m"), "category": cat,
                             "amount": round(base + rnd.uniform(-jitter, jitter), 2),
                             "vendor": {"Rent": "Oak Street Properties", "Payroll": "Staff",
                                        "Marketing": rnd.choice(["Search ads", "Social ads", "Print flyers"]),
                                        "Utilities": "City Power & Water", "Software": "Cloud POS",
                                        "Shipping": rnd.choice(["Parcel Co", "Freight Fast"]),
                                        "Insurance": "SafeHarbor Mutual"}[cat]})
        m = (m.replace(day=28) + timedelta(days=4)).replace(day=1)
    exp_csv = out / "expenses.csv"
    pd.DataFrame(expenses).to_csv(exp_csv, index=False)
    return [sales_xlsx, cust_csv, inv, exp_csv]
