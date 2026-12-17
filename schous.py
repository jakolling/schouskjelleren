"""Schous Brewery Manager: production, stock, purchases, products and orders.

Como rodar:   streamlit run schous.py
Configuração: .streamlit/secrets.toml OU variáveis de ambiente (ver HOSTING.md)
Banco:        Postgres (DATABASE_URL). Sem DATABASE_URL, usa um arquivo SQLite local.

Mapa do arquivo
  1. Núcleo      configuração, esquema do banco, cache, transações, login
  2. Regras      estoque, custo médio, brassagem, envase, pedidos, backup, PDF
  3. Interface   componentes reutilizáveis (tabelas, linhas de itens, tanques)
  4. Páginas     uma função por página
"""
import base64
import calendar
import hmac
import html
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import bcrypt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sqlalchemy import create_engine, event, text

log = logging.getLogger("schous")
if int(pd.__version__.split(".")[0]) < 3:
    pd.options.mode.copy_on_write = True  # permite compartilhar o cache sem copiar

st.set_page_config(page_title="Schous Brewery Manager", page_icon=":material/sports_bar:", layout="wide")


# =====================================================================
# 1. NÚCLEO
# =====================================================================
def setting(name, default=None):
    """Lê uma configuração dos secrets (raiz ou seção [app]) ou do ambiente."""
    try:
        if name in st.secrets:
            return st.secrets[name]
        app = st.secrets.get("app", {})
        if name.lower() in app:
            return app[name.lower()]
    except Exception:
        pass  # sem secrets.toml
    return os.getenv(name, default)


def flag(name, default=False):
    return str(setting(name, default)).strip().lower() in {"1", "true", "yes", "y", "on"}


TZ = ZoneInfo(str(setting("APP_TZ", "Europe/Oslo")))
CUR = str(setting("CURRENCY", "NOK"))
CACHE_TTL = int(setting("CACHE_TTL", 600))


def now():
    """Hora local, sem fuso. O banco guarda a hora de parede como se fosse UTC."""
    return datetime.now(TZ).replace(tzinfo=None, microsecond=0)


def today():
    return now().date()


# ---------- Esquema ----------
# T texto, F decimal, I inteiro, B id, D data, Z data e hora, X bytes
SCHEMA = {
    "breweries": ("id_brewery", "name:T type:T address:T city:T state:T country:T postal_code:T contact_person:T contact_phone:T contact_email:T default_batch_size:F annual_capacity_hl:F status:T license_number:T established_date:D has_lab:I description:T created_date:Z"),
    "suppliers": ("id_supplier", "name:T contact_person:T phone:T email:T address:T city:T country:T website:T lead_days:F notes:T status:T created_date:Z"),
    "ingredients": ("id_ingredient", "name:T manufacturer:T category:T supplier_id:B supplier_name:T supplier:T origin:T unit:T stock:F unit_cost:F use_manual_cost:I unit_cost_manual:F manual_cost_notes:T manual_cost_updated:Z low_stock_threshold:F alpha_acid:F lot_number:T expiry_date:D cost_per_unit:F notes:T status:T last_updated:Z created_date:Z"),
    "stock_movements": ("id_stock_move", "movement_date:Z ingredient_id:T ingredient_name:T delta_qty:F direction:T unit:T reason:T source:T destination:T ref_table:T ref_id:B batch_id:B prod_event_id:B order_id:B order_number:T created_by:T notes:T created_date:Z"),
    "purchases": ("id_purchase", "ingredient_id:T ingredient_name:T supplier_id:T supplier_name:T quantity:F unit:T total_cost:F purchase_date:D notes:T created_date:Z"),
    "purchase_orders": ("id_purchase_order", "transaction_type:T supplier:T order_number:T date:D freight_total:F notes:T recorded_by:T corrects_id:B expected_date:D created_date:Z"),
    "purchase_order_items": ("id_purchase_item", "purchase_order_id:B ingredient:T quantity:F unit:T unit_price:F freight_per_unit:F effective_unit_cost:F total_cost:F lot_number:T expiry_date:D created_date:Z"),
    "recipes": ("id_recipe", "name:T style:T batch_volume:F efficiency:F og:F fg:F abv:F ibus:F ebc:F brewery_id:T brewery_name:T tank_days:F description:T notes:T created_date:Z"),
    "recipe_items": ("id_recipe_item", "recipe_id:T ingredient_id:T ingredient_name:T quantity:F unit:T notes:T"),
    "production_orders": ("id_order", "id_recipe:T brewery_id:T planned_volume:F status:T start_date:D end_date:D equipment:T batch_id:T notes:T created_date:Z"),
    "production_batches": ("id_batch", "batch_code:T recipe_id:T recipe_name:T brewery_id:T planned_date:D planned_volume_l:F brewhouse:T status:T stage:T planned_vessel:T planned_end:D current_vessel:T volume_remaining_l:F brewed_volume_l:F og:F efficiency:F loss_l:F finished_date:D cancelled_reason:T cancelled_by:T cancelled_at:Z notes:T created_by:T created_date:Z"),
    "production_events": ("id_prod_event", "batch_id:B event_type:T event_date:Z from_vessel:T to_vessel:T notes:T meta:T created_by:T created_date:Z"),
    "production_consumptions": ("id_consumption", "batch_id:B prod_event_id:B ingredient_id:T ingredient_name:T quantity:F unit:T unit_cost:F total_cost:F lot_number:T meta:T created_date:Z"),
    "production_keg_runs": ("id_keg_run", "batch_id:B prod_event_id:B product_name:T keg_size_l:F keg_count:I beer_volume_l:F packaging_item:T packaging_qty:F warehouse:T estimated_cost:F actual_cost:F composite_id:B composite_name:T units_produced:F output_unit:T notes:T created_date:Z"),
    "inventory_counts": ("id_count", "count_date:D status:T notes:T created_by:T closed_by:T closed_at:Z created_date:Z"),
    "inventory_count_items": ("id_count_item", "count_id:B grp:T item_key:T name:T detail:T category:T place:T unit:T system_qty:F counted_qty:F unit_cost:F counted_by:T counted_at:Z created_date:Z"),
    "serving_tanks": ("id_serving", "batch_id:B prod_event_id:B vessel:T filled_l:F remaining_l:F dumped_l:F filled_date:D emptied_date:D levels:T notes:T created_by:T created_date:Z"),
    "composite_products": ("id_composite", "name:T sku:T recipe_id:T recipe_name:T output_unit:T beer_liters_per_unit:F manual_unit_price:F price_currency:T kegging_unit_cost:F unit_price_source:T last_unit_price_update:Z notes:T status:T created_date:Z"),
    "composite_product_items": ("id_composite_item", "composite_id:B component_type:T component_name:T quantity:F unit:T notes:T created_date:Z"),
    "composite_inventory": ("id_composite_inventory", "composite_id:B composite_name:T warehouse:T quantity_units:F movement_date:Z reason:T unit_cost:F total_cost:F currency:T sales_order_id:B prod_event_id:B batch_id:B notes:T created_date:Z"),
    "deposits": ("id_deposit", "name:T address:T city:T country:T notes:T status:T created_date:Z"),
    "customers": ("id_customer", "name:T org_no:T email:T phone:T billing_address:T delivery_address:T notes:T status:T created_date:Z"),
    "sales_orders": ("id_sales_order", "order_no:T order_date:D delivery_date:D customer_id:B customer_name:T deposit_id:B deposit_name:T status:T currency:T subtotal:F total:F confirmed_date:D fulfilled_date:D notes:T created_by:T created_date:Z"),
    "sales_order_items": ("id_sales_order_item", "sales_order_id:B product_id:B product_name:T quantity:F unit:T unit_price:F line_total:F notes:T created_date:Z"),
    "calendar_events": ("id_event", "title:T event_type:T start_date:D end_date:D equipment:T batch_id:T notes:T created_by:T created_date:Z"),
    "equipment": ("id_equipment", "brewery_id:T name:T type:T capacity_liters:F unit:T manufacturer:T model:T serial_number:T material:T status:T install_date:D next_maintenance:D cleaning_frequency:T cleaning_due:D pressure_rating:F has_jacket:I has_sight_glass:I notes:T created_date:Z"),
    "tasks": ("id_task", "title:T task_type:T equipment:T due_date:D priority:T description:T status:T done_date:D created_by:T created_date:Z"),
    "team_members": ("id_member", "name:T role:T email:T phone:T status:T notes:T created_date:Z"),
    "admin_backups": ("id_backup", "filename:T uploaded_at:Z uploaded_by:T note:T content:X"),
}
PK = {t: v[0] for t, v in SCHEMA.items()}
COLS = {t: dict(c.split(":") for c in v[1].split()) for t, v in SCHEMA.items()}
DATA_TABLES = [t for t in SCHEMA if t != "admin_backups"]
# Bancos antigos podem ter outro nome para a chave primária
PK_ALIASES = {"recipes": ["id_receipt"], "recipe_items": ["id_item"], "composite_products": ["id_composite_product"]}
# Colunas antigas equivalentes: lidas quando a principal está vazia, gravadas em conjunto
ALIASES = {
    "recipes": {"name": ["recipe_name"], "style": ["beer_style"], "batch_volume": ["batch_size"], "description": ["notes"],
                "efficiency": ["brewhouse_efficiency", "brew_efficiency", "bh_efficiency", "efficiency_pct", "efficiency_percent"],
                "og": ["target_og", "og_target", "original_gravity"], "fg": ["target_fg", "fg_target", "final_gravity"],
                "ibus": ["ibu"], "ebc": ["color_ebc", "srm"], "brewery_id": ["id_brewery", "target_brewery_id"], "brewery_name": ["target_brewery_name"]},
    "recipe_items": {"recipe_id": ["id_recipe", "id_receipt"], "ingredient_name": ["ingredient"]},
    "composite_products": {"recipe_id": ["beer_recipe_id"], "recipe_name": ["beer_recipe_name"]},
    "ingredients": {"supplier_name": ["supplier"], "unit_cost": ["cost_per_unit"]},
    "equipment": {"capacity_liters": ["capacity"]},
    "purchases": {"ingredient_name": ["ingredient"], "supplier_name": ["supplier"], "purchase_date": ["date"]},
}
DEFAULTS = {"status": "Active"}
PG_TYPE = {"T": "TEXT", "F": "DOUBLE PRECISION", "I": "INTEGER", "B": "BIGINT", "D": "DATE", "Z": "TIMESTAMPTZ", "X": "BYTEA"}
LITE_TYPE = {"T": "TEXT", "F": "REAL", "I": "INTEGER", "B": "INTEGER", "D": "DATE", "Z": "TIMESTAMP", "X": "BLOB"}


class UserError(Exception):
    """Erro com mensagem feita para quem está usando o app."""


def txt(v):
    if v is None or v is pd.NaT or (isinstance(v, float) and v != v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"nan", "none", "nat", "<na>"} else s


def num(v, default=0.0):
    try:
        f = float(v)
        return default if f != f or f in (float("inf"), float("-inf")) else f
    except (TypeError, ValueError):
        return default


def sid(v):
    """Normaliza ids: 3, 3.0 e '3.0' viram '3'."""
    s = txt(v)
    return s[:-2] if s.endswith(".0") and s[:-2].lstrip("-").isdigit() else s


def kind_of(db_type):
    """Tipo do banco -> código de uma letra."""
    t = str(db_type).lower()
    if "timestamp" in t or t == "datetime":
        return "Z"
    if t == "date":
        return "D"
    if "int" in t or "serial" in t:
        return "B"
    if any(k in t for k in ("double", "real", "numeric", "float", "decimal")):
        return "F"
    return "X" if t in {"bytea", "blob"} else ("O" if t in {"boolean", "bool"} else "T")


def is_id(table, col):
    return col == PK[table] or col == "id" or col.endswith("_id") or col.startswith("id_")


class DB:
    """Conexão, esquema e cache de tabelas, compartilhados por todos os usuários.

    Cada tabela tem uma versão. Uma gravação só invalida as tabelas que mudou, e a
    leitura busca todas as tabelas vencidas numa única ida ao banco.
    """

    def __init__(self, url):
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://"):]
        self.pg = url.startswith("postgresql")
        if self.pg:
            self.engine = create_engine(url, pool_pre_ping=True, pool_recycle=240, pool_size=5, max_overflow=5,
                                        executemany_mode="values_plus_batch", connect_args={"connect_timeout": 15})
        else:
            self.engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 15})

            @event.listens_for(self.engine, "connect")
            def _wal(c, _):
                c.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.RLock()
        self.store, self.ver = {}, {}
        self.cols, self.pk = {}, {}
        self.migrate()

    # --- esquema ---
    def _introspect(self, c):
        cols = {}
        if self.pg:
            for t, col, typ in c.execute(text("SELECT table_name, column_name, data_type FROM information_schema.columns "
                                              "WHERE table_schema = current_schema() ORDER BY ordinal_position")):
                cols.setdefault(t, {})[col] = kind_of(typ)
        else:
            for t in SCHEMA:
                r = c.execute(text(f'PRAGMA table_info("{t}")')).fetchall()
                if r:
                    cols[t] = {x[1]: kind_of(x[2]) for x in r}
        return cols

    def migrate(self):
        """Cria o que falta. Só adiciona tabelas e colunas; nunca apaga nem renomeia."""
        types = PG_TYPE if self.pg else LITE_TYPE
        with self.engine.begin() as c:
            have = self._introspect(c)
            changed = False
            for t, pk in PK.items():
                if t not in have:
                    body = [f"{pk} " + ("BIGSERIAL PRIMARY KEY" if self.pg else "INTEGER PRIMARY KEY AUTOINCREMENT")]
                    for col, k in COLS[t].items():
                        d = " DEFAULT CURRENT_TIMESTAMP" if col in {"created_date", "uploaded_at"} else ""
                        d = d or (f" DEFAULT '{DEFAULTS[col]}'" if col in DEFAULTS else "")
                        body.append(f"{col} {types[k]}{d}")
                    c.execute(text(f"CREATE TABLE IF NOT EXISTS {t} ({', '.join(body)})"))
                    changed = True
                else:
                    for col, k in COLS[t].items():
                        if col not in have[t]:
                            c.execute(text(f"ALTER TABLE {t} ADD COLUMN {col} {types[k]}"))
                            changed = True
            self.cols = self._introspect(c) if changed else have
        for t, pk in PK.items():
            cand = [pk, "id", *PK_ALIASES.get(t, [])]
            self.pk[t] = next((x for x in cand if x in self.cols[t]), pk)

    # --- leitura ---
    def _shape(self, t, rows):
        cols = self.cols[t]
        df = pd.DataFrame(rows, columns=list(cols))
        for c, k in cols.items():
            s = df[c]
            if is_id(t, c):
                df[c] = pd.Series([sid(v) for v in s], index=df.index, dtype=object)
            elif k in "FB":
                df[c] = pd.to_numeric(s, errors="coerce").astype(float)
            elif k == "O":
                df[c] = s.map(lambda v: 1.0 if v in (True, 1, "true", "t") else 0.0).astype(float)
            elif k in "DZ":
                d = pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")
                df[c] = d.dt.tz_localize(None).astype("datetime64[ns]")
            elif k == "T":
                df[c] = pd.Series([txt(v) for v in s], index=df.index, dtype=object)
        for main, olds in ALIASES.get(t, {}).items():
            for o in olds:
                if o in df and main in df:
                    empty = df[main].isna() | (df[main].astype(str) == "")
                    if empty.any():
                        df[main] = df[main].where(~empty, df[o])
        if self.pk[t] != PK[t]:
            df[PK[t]] = df[self.pk[t]]
        if len(df):
            order = pd.to_numeric(df[PK[t]], errors="coerce")
            df = df.loc[order.sort_values(kind="stable").index].reset_index(drop=True)
        return df

    def load(self, *tables):
        """Garante as tabelas em cache e devolve {tabela: DataFrame}."""
        t0 = time.monotonic()
        with self.lock:
            stale = [t for t in tables if t not in self.store or self.store[t][0] != self.ver.get(t, 0) or t0 - self.store[t][1] > CACHE_TTL]
            if stale:
                vers = {t: self.ver.get(t, 0) for t in stale}
                with self.engine.connect() as c:
                    if self.pg:
                        q = " UNION ALL ".join(f"SELECT '{t}', COALESCE((SELECT json_agg(row_to_json(x)) FROM {t} x), '[]')::text" for t in stale)
                        raw = {t: json.loads(j) for t, j in c.execute(text(q))}
                    else:
                        raw = {t: [dict(r) for r in c.execute(text(f"SELECT * FROM {t}")).mappings()] for t in stale}
                for t in stale:
                    self.store[t] = (vers[t], t0, self._shape(t, raw[t]))
            return {t: self.store[t][2] for t in tables}

    def bump(self, tables):
        with self.lock:
            for t in tables:
                self.ver[t] = self.ver.get(t, 0) + 1

    # --- gravação ---
    def value(self, t, col, v):
        """Converte o valor para o tipo real da coluna."""
        k = self.cols[t].get(col, "T")
        if v is None or v is pd.NaT or (isinstance(v, float) and v != v):
            return None
        if k == "X":
            return bytes(v)
        if k in "DZ":
            if isinstance(v, str) and not v.strip():
                return None
            d = pd.to_datetime(v, errors="coerce")
            if pd.isna(d):
                return None
            if d.tzinfo is not None:
                d = d.tz_convert("UTC").tz_localize(None)
            d = d.to_pydatetime()
            return d.date() if k == "D" else (d.replace(tzinfo=timezone.utc) if self.pg else d)
        if k == "O":
            return bool(num(v)) if not isinstance(v, bool) else v
        if k == "B":
            s = sid(v)
            return int(num(s)) if s else None
        if k == "F":
            return num(v, None)
        return sid(v) if is_id(t, col) else str(v)

    def key(self, t, v):
        return self.value(t, self.pk[t], v)


def database_url():
    return str(setting("DATABASE_URL") or f"sqlite:///{os.getenv('SQLITE_FILE', 'brewery_database.db')}")


@st.cache_resource(show_spinner="Connecting to the database")
def get_db(url):
    return DB(url)


def db():
    return get_db(database_url())


def T(table):
    """Tabela em cache. Trate como somente leitura (use .copy() ou .assign())."""
    return db().load(table)[table]


def need(*tables):
    """Pré-carrega várias tabelas numa ida só ao banco."""
    db().load(*tables)


class Tx:
    """Uma transação: ou tudo é gravado, ou nada é."""

    def __init__(self, conn):
        self.c, self.db, self.touched = conn, db(), set()
        self.user = st.session_state.get("auth_user", "admin")

    def _row(self, t, d):
        cols, out = self.db.cols[t], {}
        for k, v in d.items():
            if k == PK[t] or k not in cols:
                continue
            out[k] = self.db.value(t, k, v)
        for main, olds in ALIASES.get(t, {}).items():
            if main in d:
                for o in olds:
                    if o in cols and o not in d:
                        out[o] = self.db.value(t, o, d[main])
        return out

    def insert(self, t, d):
        return self.insert_many(t, [d])[0]

    def insert_many(self, t, rows):
        """Insere e devolve os ids. Só o caso de uma linha devolve id com certeza."""
        if not rows:
            return []
        self.touched.add(t)
        rows = [self._row(t, r) for r in rows]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        rows = [{k: r.get(k) for k in keys} for r in rows]
        sql = f"INSERT INTO {t} ({', '.join(keys)}) VALUES ({', '.join(':' + k for k in keys)})"
        if len(rows) > 1:
            self.c.execute(text(sql), rows)
            return []
        if self.db.pg:
            return [sid(self.c.execute(text(f"{sql} RETURNING {self.db.pk[t]}"), rows[0]).scalar())]
        return [sid(self.c.execute(text(sql), rows[0]).lastrowid)]

    def update(self, t, id_, d):
        self.touched.add(t)
        row = self._row(t, d)
        if not row:
            return
        n = self.c.execute(text(f"UPDATE {t} SET {', '.join(f'{k} = :{k}' for k in row)} WHERE {self.db.pk[t]} = :pk_"),
                           {**row, "pk_": self.db.key(t, id_)}).rowcount
        if not n:
            raise UserError("This record no longer exists. Someone may have deleted it. Refresh the page.")

    def delete(self, t, id_):
        self.touched.add(t)
        self.c.execute(text(f"DELETE FROM {t} WHERE {self.db.pk[t]} = :v"), {"v": self.db.key(t, id_)})

    def delete_where(self, t, col, v):
        """Apaga as linhas de um pai. Compara como a leitura: um id antigo gravado como '3.0' ou na coluna antiga é o mesmo '3'."""
        self.touched.add(t)
        olds = [c for c in ALIASES.get(t, {}).get(col, []) if c in self.db.cols[t]]
        if is_id(t, col) and (olds or self.db.cols[t].get(col) == "T"):
            pk = self.db.pk[t]
            rows = self.rows(f"SELECT {', '.join(dict.fromkeys([pk, col, *olds]))} FROM {t}")
            ids = [r[pk] for r in rows if next((s for s in (sid(r[c]) for c in (col, *olds)) if s), "") == sid(v)]
            if ids:
                self.c.execute(text(f"DELETE FROM {t} WHERE {pk} = :i"), [{"i": i} for i in ids])
            return
        self.c.execute(text(f"DELETE FROM {t} WHERE {col} = :v"), {"v": self.db.value(t, col, v)})

    def get(self, t, id_):
        """Lê a linha atual do banco e a trava até o fim da transação."""
        lock = " FOR UPDATE" if self.db.pg else ""
        r = self.c.execute(text(f"SELECT * FROM {t} WHERE {self.db.pk[t]} = :v{lock}"), {"v": self.db.key(t, id_)}).mappings().fetchone()
        if r is None:
            raise UserError("This record no longer exists. Refresh the page.")
        return dict(r)

    def rows(self, sql, **p):
        return [dict(r) for r in self.c.execute(text(sql), p).mappings()]

    def rename(self, old, new, *targets):
        """Propaga um nome novo para as tabelas que guardam o nome, não o id."""
        if not old or old == new:
            return
        for target in targets:
            t, col = target.split(".")
            if col in self.db.cols.get(t, {}):
                self.touched.add(t)
                self.c.execute(text(f"UPDATE {t} SET {col} = :n WHERE {col} = :o"), {"n": new, "o": old})


@contextmanager
def tx():
    if not can_write():
        raise UserError("You are in read-only mode. Sign in as admin and turn on editing to save changes.")
    with db().engine.begin() as c:
        t = Tx(c)
        yield t
    db().bump(t.touched)


# ---------- Login ----------
def auth_users():
    """Usuários dos secrets (mesmo formato de antes) ou das variáveis ADMIN_USER e ADMIN_PASSWORD(_HASH)."""
    users = {}
    try:
        users = {k: dict(v) for k, v in st.secrets["auth"]["credentials"]["usernames"].items()}
    except Exception:
        pass
    u, h, p = setting("ADMIN_USER"), setting("ADMIN_PASSWORD_HASH"), setting("ADMIN_PASSWORD")
    if u and (h or p):
        users[str(u)] = {"name": str(setting("ADMIN_NAME", u)), "password": str(h or ""), "plain": str(p or "") if not h else "", "role": "admin"}
    return users


@st.cache_resource
def _login_guard():
    return {}


def try_login(username, password):
    """Devolve None se entrou, ou a mensagem de erro."""
    guard, key = _login_guard(), (username or "").strip().lower()
    fails, until = guard.get(key, (0, 0))
    if time.time() < until:
        return f"Too many attempts. Try again in {int(until - time.time()) + 1} seconds."
    u = auth_users().get((username or "").strip())
    ok = False
    if u and password:
        if u.get("plain"):
            ok = hmac.compare_digest(password.encode(), u["plain"].encode())
        else:
            try:
                ok = bcrypt.checkpw(password.encode(), str(u.get("password", "")).encode())
            except ValueError:
                ok = False
    if not ok:
        if len(guard) > 500:
            guard.clear()
        guard[key] = (fails + 1, time.time() + (30 if fails + 1 >= 5 else 0))
        return "Wrong username or password."
    guard.pop(key, None)
    role = u.get("role", "viewer")
    st.session_state.update(logged_in=True, auth_user=username.strip(), auth_name=u.get("name", username), auth_role=role, visualization_mode=role != "admin")
    return None


def is_admin():
    return bool(st.session_state.get("logged_in")) and st.session_state.get("auth_role") == "admin"


def can_write():
    return is_admin() and not st.session_state.get("visualization_mode", True) and not flag("READ_ONLY")


# ---------- Mensagens e ações ----------
def flash(msg, icon=":material/check_circle:"):
    """Mensagem que sobrevive ao rerun."""
    st.session_state.setdefault("_flash", []).append((msg, icon))


def act(fn, ok=None, then=None):
    """Executa uma gravação. Mostra o erro em linguagem clara ou confirma e atualiza a tela."""
    try:
        res = fn()
    except UserError as e:
        st.error(str(e), icon=":material/error:")
        return None
    except Exception as e:
        log.exception("write failed")
        st.error(f"Nothing was saved. The database refused the change: {str(getattr(e, 'orig', e)).splitlines()[0][:200]}", icon=":material/error:")
        return None
    if then:
        then(res)
    msg = ok(res) if callable(ok) else ok
    if msg:
        flash(msg)
    st.rerun()


# =====================================================================
# 2. REGRAS DO NEGÓCIO
# =====================================================================
DONE = {"completed", "done", "finished"}  # a versão antiga também aceitava Done e Finished
CLOSED = {"completed", "cancelled", "canceled", "done", "finished"}
FACTOR = {"kg": ("m", 1000), "g": ("m", 1), "lb": ("m", 453.59237), "oz": ("m", 28.349523), "l": ("v", 1000), "ml": ("v", 1),
          "hl": ("v", 100000), "gram": ("m", 1), "grams": ("m", 1), "kilogram": ("m", 1000), "liter": ("v", 1000), "liters": ("v", 1000)}


def convert(qty, a, b):
    """Converte entre unidades de massa ou de volume. Devolve None se não forem compatíveis."""
    a, b = txt(a).lower(), txt(b).lower()
    if a == b or not a or not b:
        return float(qty)
    fa, fb = FACTOR.get(a), FACTOR.get(b)
    if not fa or not fb or fa[0] != fb[0]:
        return None
    return float(qty) * fa[1] / fb[1]


def to_stock(qty, unit, stock_unit, name=""):
    q = convert(qty, unit, stock_unit)
    if q is None:
        raise UserError(f"{name}: can't convert {unit} to {stock_unit}. Fix the unit in the recipe or in Ingredients.")
    return q


def abv(og, fg):
    """Teor alcoólico pela fórmula de Balling, com OG e FG em °P."""
    og, fg = num(og), num(fg)
    if og <= 0 or fg >= og:
        return 0.0
    real = 0.1808 * og + 0.8192 * fg
    abw = (og - real) / (2.0665 - 0.010665 * og)
    sg = 1 + fg / (258.6 - 227.1 * fg / 258.2)
    return abw * sg / 0.794


def norm(s):
    return re.sub(r"\s+", " ", txt(s)).lower()


def unit_costs(df):
    """Custo usado nos cálculos: o manual, se ligado; senão, o calculado pelas compras."""
    manual = pd.to_numeric(df["unit_cost_manual"], errors="coerce").fillna(0)
    use = (pd.to_numeric(df["use_manual_cost"], errors="coerce").fillna(0) > 0) & (manual > 0)
    return pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0).where(~use, manual)


def ingredients():
    df = T("ingredients")
    cost = unit_costs(df)
    stock = df["stock"].fillna(0)
    return df.assign(stock=stock, cost=cost, value=stock.clip(lower=0) * cost, low_stock_threshold=df["low_stock_threshold"].fillna(0),
                     low=stock < df["low_stock_threshold"].fillna(0))


def ing_index():
    """{nome normalizado: linha} para achar ingredientes pelo nome, como as tabelas antigas fazem."""
    out = {}
    for r in ingredients().to_dict("records"):
        out.setdefault(norm(r["name"]), r)
    return out


def ing_ids():
    return {r["id_ingredient"]: r for r in ingredients().to_dict("records")}


def ing_row(name, iid, idx, ids):
    """O ingrediente pelo id, se o nome ainda confere (dois fornecedores podem ter o mesmo nome); senão, pelo nome."""
    r = ids.get(sid(iid))
    return r if r and norm(r["name"]) == norm(name) else idx.get(norm(name))


def move_stock(t, moves, **ctx):
    """Soma as variações no estoque e registra cada uma no histórico.

    moves: [(linha do ingrediente, variação na unidade do estoque)]. A conta é feita pelo banco
    (stock = stock + x), então duas pessoas gravando ao mesmo tempo não se sobrescrevem.
    """
    moves = [(r, float(d)) for r, d in moves if abs(float(d)) > 1e-9]
    if not moves:
        return
    t.touched |= {"ingredients", "stock_movements"}
    pk = t.db.pk["ingredients"]
    t.c.execute(text(f"UPDATE ingredients SET stock = COALESCE(stock, 0) + :d, last_updated = CURRENT_TIMESTAMP WHERE {pk} = :i"),
                [{"d": d, "i": t.db.key("ingredients", r["id_ingredient"])} for r, d in moves])
    when = ctx.pop("movement_date", None) or now()
    src, dst = ctx.pop("source", None), ctx.pop("destination", None)
    t.insert_many("stock_movements", [{"movement_date": when, "ingredient_id": r["id_ingredient"], "ingredient_name": r["name"], "delta_qty": d, "direction": "IN" if d > 0 else "OUT",
                                       "unit": r["unit"], "source": src or ("Adjustment" if d > 0 else "Inventory"),
                                       "destination": dst or ("Inventory" if d > 0 else "Adjustment"), "created_by": t.user, **ctx} for r, d in moves])


def check_stock(t, needs, allow=False):
    """Confere o estoque atual no banco (não no cache) e trava as linhas até gravar."""
    short = []
    for r, q in sorted(needs, key=lambda x: int(num(x[0]["id_ingredient"]))):
        have = num(t.get("ingredients", r["id_ingredient"]).get("stock"))
        if have + 1e-9 < q:
            short.append(f"{r['name']}: need {fmt(q)} {r['unit']}, have {fmt(have)}")
    if short and not allow:
        raise UserError("Not enough stock, so nothing was saved. " + "; ".join(short) + ".")


# ---------- Compras ----------
TX_TYPES = ["Purchase", "Return", "Adjustment", "Sample", "Other"]


def purchase_lines(lines, freight, by="Quantity"):
    """Rateia o frete entre os itens, por quantidade ou por valor."""
    qty = sum(x["qty"] for x in lines)
    val = sum(x["qty"] * x["price"] for x in lines)
    out = []
    for x in lines:
        if by == "Value" and val > 0:
            f = freight * x["price"] / val
        else:
            f = freight / qty if qty else 0
        out.append({**x, "freight": f, "eff": x["price"] + f, "total": x["qty"] * (x["price"] + f)})
    return out


def save_purchase(kind, supplier, number, day, freight, notes, lines, corrects=None, po=None, rest=None):
    """Grava o pedido, os itens, o estoque e o custo médio ponderado.

    Compra: soma ao estoque e entra na média. Devolução: tira do estoque e sai da média.
    Ajuste, amostra e outros: só mexem no estoque. Com po, recebe um pedido que estava em aberto.
    """
    sign = 1 if kind == "Purchase" else -1
    money_ = {"Purchase": 1, "Return": -1}.get(kind, 0)
    head = {"transaction_type": kind, "supplier": supplier, "order_number": number, "date": day, "freight_total": freight if kind == "Purchase" else 0, "notes": notes, "corrects_id": corrects}
    with tx() as t:
        if po:
            if txt(t.get("purchase_orders", po).get("transaction_type")) != "Ordered":
                raise UserError("This order was already received or cancelled.")
            t.update("purchase_orders", po, head)
            t.delete_where("purchase_order_items", "purchase_order_id", po)
        else:
            po = t.insert("purchase_orders", {**head, "recorded_by": t.user})
        insert_po_items(t, po, lines, money_)
        if rest:  # o que ainda não chegou continua em aberto
            t.update("purchase_orders", po, {"expected_date": None})
            insert_po_items(t, t.insert("purchase_orders", {"transaction_type": "Ordered", "supplier": supplier, "order_number": number, "date": rest["date"], "expected_date": rest["expected"], "freight_total": 0, "notes": notes, "recorded_by": t.user}), rest["lines"])
        if kind in {"Purchase", "Return"}:
            agg = {}
            for x in lines:
                a = agg.setdefault(x["row"]["id_ingredient"], [0.0, 0.0, "", None])
                a[0] += x["qty"]
                a[1] += x["qty"] * x["eff"]
                a[2], a[3] = x.get("lot") or a[2], x.get("expiry") or a[3]
            for iid, (q, v, lot, exp) in sorted(agg.items(), key=lambda kv: int(num(kv[0]))):
                cur = t.get("ingredients", iid)
                st0, c0 = max(num(cur.get("stock")), 0), num(cur.get("unit_cost"))
                left = st0 + sign * q
                new = (st0 * c0 + sign * v) / left if left > 1e-9 else c0
                if kind == "Purchase" and (st0 <= 0 or c0 <= 0):
                    new = v / q if q else c0
                d = {**({"unit_cost": new} if new > 0 else {}), **({"lot_number": lot} if lot and sign > 0 else {}), **({"expiry_date": exp} if exp and sign > 0 else {})}
                if d:
                    t.update("ingredients", iid, d)
        move_stock(t, [(x["row"], sign * x["qty"]) for x in lines], reason=kind, movement_date=day, source=supplier if sign > 0 else "Inventory",
                   destination="Inventory" if sign > 0 else supplier, ref_table="purchase_orders", ref_id=po, order_id=po, order_number=number, notes=notes)
    return po


def insert_po_items(t, po, lines, sign=1):
    t.insert_many("purchase_order_items", [{"purchase_order_id": po, "ingredient": x["row"]["name"], "quantity": x["qty"], "unit": x["row"]["unit"], "unit_price": x["price"], "freight_per_unit": x.get("freight", 0),
                                            "effective_unit_cost": x.get("eff", x["price"]), "total_cost": sign * x.get("total", x["qty"] * x["price"]), "lot_number": x.get("lot") or "", "expiry_date": x.get("expiry")} for x in lines])


def place_order(supplier, number, day, expected, notes, lines):
    """Pedido feito ao fornecedor, ainda sem chegar: não mexe no estoque."""
    if not lines:
        raise UserError("Add at least one item with a quantity.")
    with tx() as t:
        po = t.insert("purchase_orders", {"transaction_type": "Ordered", "supplier": supplier, "order_number": number, "date": day, "expected_date": expected, "freight_total": 0, "notes": notes, "recorded_by": t.user})
        insert_po_items(t, po, lines)
    return po


def open_orders():
    """Itens pedidos e ainda não recebidos."""
    po = T("purchase_orders")
    po = po[po["transaction_type"] == "Ordered"]
    it = T("purchase_order_items")
    return it.drop(columns=["created_date"], errors="ignore").merge(po[["id_purchase_order", "supplier", "order_number", "date", "expected_date", "notes"]], left_on="purchase_order_id", right_on="id_purchase_order", how="inner")


def purchases_flat():
    """Uma linha por item comprado, com o valor já no sinal certo (devolução é negativa, ajuste é zero)."""
    it, po = T("purchase_order_items"), T("purchase_orders")
    cols = ["id_purchase_order", "transaction_type", "supplier", "order_number", "date", "freight_total", "notes", "corrects_id"]
    po = po[po["transaction_type"] != "Ordered"]
    it = it[~it["purchase_order_id"].isin(T("purchase_orders").query("transaction_type == 'Ordered'")["id_purchase_order"])]
    df = it.drop(columns=["created_date"], errors="ignore").merge(po[cols], left_on="purchase_order_id", right_on="id_purchase_order", how="left")
    amount = df["total_cost"].fillna(0).abs()
    df["spend"] = amount.where(df["transaction_type"] == "Purchase", -amount).where(df["transaction_type"].isin(["Purchase", "Return"]), 0.0)
    df["qty_signed"] = df["quantity"].fillna(0).where(df["transaction_type"] == "Purchase", -df["quantity"].fillna(0))
    old = T("purchases")
    if len(old):
        df = pd.concat([df, pd.DataFrame({"id_purchase_order": "", "transaction_type": "Purchase", "supplier": old["supplier_name"], "order_number": "", "date": old["purchase_date"],
                                          "ingredient": old["ingredient_name"], "quantity": old["quantity"], "unit": old["unit"], "spend": old["total_cost"].fillna(0),
                                          "effective_unit_cost": old["total_cost"] / old["quantity"].where(old["quantity"] > 0), "qty_signed": old["quantity"], "notes": old["notes"]})], ignore_index=True)
    return df


# ---------- Receitas ----------
def recipe_items(rid):
    """Itens da receita. A coluna ing é o ingrediente exato; itens antigos só têm o nome."""
    ri = T("recipe_items")
    ri = ri[ri["recipe_id"] == sid(rid)]
    idx, ids = ing_index(), ing_ids()
    return ri.assign(ing=pd.Series([(ing_row(n, i, idx, ids) or {}).get("id_ingredient") or f"?{n}" for n, i in zip(ri["ingredient_name"], ri["ingredient_id"])], index=ri.index, dtype=object))


def recipe_cost(rid):
    """(custo total, itens sem cadastro ou com unidade incompatível)."""
    ids, total, bad = ing_ids(), 0.0, []
    for r in recipe_items(rid).to_dict("records"):
        row = ids.get(r["ing"])
        q = convert(num(r["quantity"]), r["unit"], row["unit"]) if row else None
        if q is None:
            bad.append(r["ingredient_name"])
        else:
            total += q * row["cost"]
    return total, bad


def save_recipe(rid, d, lines):
    if not d["name"].strip():
        raise UserError("Give the recipe a name.")
    if d["og"] > 0 and d["fg"] >= d["og"]:  # receita sem OG ainda pode ser gravada
        raise UserError("FG must be lower than OG.")
    if not lines:
        raise UserError("Add at least one ingredient with a quantity.")
    d = {**d, "name": d["name"].strip(), "abv": round(abv(d["og"], d["fg"]), 2)}
    with tx() as t:
        if rid:
            old = T("recipes").set_index("id_recipe").loc[rid, "name"]
            t.update("recipes", rid, d)
            t.delete_where("recipe_items", "recipe_id", rid)
            t.rename(old, d["name"], "production_batches.recipe_name", "composite_products.recipe_name")
            if old != d["name"]:
                t.touched.add("composite_product_items")
                t.c.execute(text("UPDATE composite_product_items SET component_name = :n WHERE component_name = :o AND LOWER(component_type) = 'beer'"), {"n": d["name"], "o": old})
        else:
            rid = t.insert("recipes", d)
        t.insert_many("recipe_items", [{"recipe_id": rid, "ingredient_id": x.get("id") or "", "ingredient_name": x["name"], "quantity": x["qty"], "unit": x["unit"]} for x in lines])
    return rid


# ---------- Produção ----------
def batches():
    df = T("production_batches")
    closed = df["status"].str.lower().isin(CLOSED)
    vol = df["volume_remaining_l"].fillna(df["brewed_volume_l"]).fillna(df["planned_volume_l"]).fillna(0)
    df = df.assign(status=df["status"].where(~df["status"].str.lower().isin(DONE), "Completed"))
    return df.assign(active=~closed, volume=vol.where(~closed, 0), label=[f"#{i}" + (f" ({c})" if c and c != i else "") + f" {n}" for i, c, n in zip(df["id_batch"], df["batch_code"], df["recipe_name"])],
                     stage_name=df["stage"].replace({"Production Order": "Planned", "": "Planned"}))


def meta(v):
    try:
        d = json.loads(v) if txt(v) else {}
        return d if isinstance(d, dict) else {}
    except (ValueError, TypeError):
        return {}


def batch_events(bid):
    ev = T("production_events")
    ev = ev[ev["batch_id"] == sid(bid)]
    return ev.assign(m=[meta(x) for x in ev["meta"]]).sort_values(["event_date", "id_prod_event"], kind="stable")


def readings(bid):
    ev = batch_events(bid)
    ev = ev[ev["event_type"].str.lower() == "reading"]
    for c, k in (("gravity", "gravity_plato"), ("temp", "temp_c"), ("pressure", "pressure_bar"), ("ph", "ph")):
        ev = ev.assign(**{c: pd.Series([num(m.get(k), None) for m in ev["m"]], index=ev.index, dtype=float)})
    return ev


def batch_cost(bid):
    """Custo dos materiais do lote: (cerveja, embalagem)."""
    c = T("production_consumptions")
    c = c[c["batch_id"] == sid(bid)]
    pack = c["meta"].str.contains('"Kegging"', regex=False)
    return float(c.loc[~pack, "total_cost"].sum()), float(c.loc[pack, "total_cost"].sum())


def tank_name(v):
    """Nome do tanque como está em Equipment, tolerando maiúsculas e espaços diferentes."""
    k = re.sub(r"\s+", "", txt(v)).lower()
    return next((n for n in T("equipment")["name"] if re.sub(r"\s+", "", n).lower() == k), txt(v)) if k else ""


def occupied():
    """{nome do tanque: lote ativo que está nele}. Dois lotes no mesmo tanque ficam em "also"."""
    b, out = batches(), {}
    for r in b[b["active"] & (b["current_vessel"] != "")].to_dict("records"):
        n = tank_name(r["current_vessel"])
        out[n] = {**r, "also": [out[n]["label"], *out[n]["also"]] if n in out else []}
    return out


def fills(open_only=False):
    """Enchimentos de tanque de serviço, com o lote de cada um."""
    f = T("serving_tanks")
    return f[f["emptied_date"].isna()] if open_only else f


def serving():
    """Cerveja nos tanques de serviço: {tanque: lote + enchimento}. O lote já pode estar encerrado.

    "fill" é o id em serving_tanks. Fica vazio nos lotes encerrados antes desta tabela existir.
    """
    b, out = batches(), {}
    by = b.set_index("id_batch", drop=False)
    old = b[~b["active"] & (b["current_vessel"] != "") & (b["volume_remaining_l"].fillna(0) > 0) & (b["status"].str.lower() == "completed")]
    for r in old.to_dict("records"):
        out[tank_name(r["current_vessel"])] = {**r, "volume": r["volume_remaining_l"], "filled": r["volume_remaining_l"], "since": as_date(r["finished_date"], today()), "levels": [], "fill": ""}
    for f in fills(True).to_dict("records"):
        r = by.loc[f["batch_id"]].to_dict() if f["batch_id"] in by.index else {"id_batch": f["batch_id"], "label": f"#{f['batch_id']}", "recipe_name": "Unknown beer", "recipe_id": "", "active": False}
        out[tank_name(f["vessel"])] = {**r, "volume": num(f["remaining_l"]), "filled": num(f["filled_l"]), "since": as_date(f["filled_date"], today()), "levels": meta(f["levels"]).get("levels", []), "fill": f["id_serving"]}
    occ = occupied()
    return {k: {**v, "stage_name": "Serving", "also": []} for k, v in out.items() if k not in occ}


def holding():
    """Todo tanque que tem cerveja, em produção ou em serviço."""
    return {**serving(), **occupied()}


def runs_out(x):
    """Dia em que o tanque de serviço deve acabar, pelo ritmo das medições. None sem medição."""
    if not x["levels"]:
        return None
    d, left = as_date(x["levels"][-1][0]), x["volume"]
    used, n = x["filled"] - left, (d - x["since"]).days if d else 0
    return d + timedelta(days=min(int(left / (used / n)), 3650)) if used > 0 and n > 0 else None


def tank_liters(cap):
    """Capacidade em litros. Valores pequenos foram cadastrados em hL."""
    cap = num(cap)
    return cap * 100 if 0 < cap <= 60 else cap


def record_serving(b, day_, into, loss, finish, notes):
    """Passa cerveja do lote para um ou mais tanques de serviço e, se for o fim, encerra o lote.

    into: {tanque: litros}. O relatório de produção já sai completo, e o tanque de serviço segue ocupado.
    """
    into = {v: q for v, q in into.items() if q > 0}
    if not into:
        raise UserError("Choose a serving tank and enter how many liters go into it.")
    with tx() as t:
        b = fresh_batch(t, b)
        src, rem = b["current_vessel"], b["volume"]
        out = sum(into.values())
        if out + loss > rem + 1e-6:
            raise UserError(f"The batch has {fmt(rem)} L, but this uses {fmt(out + loss)} L.")
        left = rem - out - loss
        if finish:
            loss, left = loss + left, 0.0
        for v in into:
            if tank_name(v) == tank_name(src):
                if not finish and left > 1e-6:
                    raise UserError(f"To serve from {v}, the whole batch has to finish. Move the rest to another tank first.")
            else:
                claim_vessel(t, v, b["id_batch"])
        done = finish or left <= 1e-6
        ev = log_event(t, b, "Serving", day_, {"loss_l": loss, "serving": into, "finished": done}, to=", ".join(into), notes=notes)
        t.insert_many("serving_tanks", [{"batch_id": b["id_batch"], "prod_event_id": ev, "vessel": v, "filled_l": q, "remaining_l": q, "filled_date": day_, "notes": notes, "created_by": t.user} for v, q in into.items()])
        d = {"loss_l": num(b["loss_l"]) + loss, "volume_remaining_l": max(left, 0)}
        if done:
            d.update(finished_date=day_, status="Completed", stage="Completed", current_vessel="")
        t.update("production_batches", b["id_batch"], d)
        for v in into:
            mark_in_use(t, v)
        if done and src and tank_name(src) not in {tank_name(v) for v in into}:
            vacate(t, src, day_)
    return done


def assign_check(b, liters):
    """Cabe no balanço do lote encerrado? Devolve (litros que saem da perda, litros acima do que foi brassado)."""
    br, kl, _, loss, _, _ = mass_balance(b)
    if br <= 0:
        return 0.0, 0.0  # lote antigo sem volume brassado: não há o que conferir
    f = fills()
    free = br - kl - float(f.loc[f["batch_id"] == b["id_batch"], "filled_l"].fillna(0).sum()) - loss
    extra = max(liters - max(free, 0), 0)
    back = min(extra, loss)
    return back, extra - back


def assign_finished(b, day_, vessel, filled, left, notes):
    """Liga um lote já encerrado ao tanque de serviço onde a cerveja está."""
    if not vessel:
        raise UserError("Choose the serving tank.")
    if filled <= 0:
        raise UserError("Enter how many liters went into the tank.")
    if left > filled + 1e-6:
        raise UserError("There can't be more beer left than went in.")
    if day_ > today():
        raise UserError("The date can't be in the future.")
    back, over = assign_check(b, filled)
    if over > 1e-6:
        raise UserError(f"That is {fmt(over)} L more than this batch has left after packaging and other serving tanks.")
    with tx() as t:
        cur = t.get("production_batches", b["id_batch"])
        if txt(cur.get("status")).lower() not in DONE:
            raise UserError("This batch is not finished. Use Add action, Serving, in Batches.")
        claim_vessel(t, vessel, b["id_batch"])
        b = {**b, **{k: cur.get(k) for k in STATE}, "current_vessel": txt(cur.get("current_vessel"))}
        ev = log_event(t, b, "Serving", day_, {"serving": {vessel: filled}, "loss_l": -back, "assigned": True}, to=vessel, notes=notes or "Assigned after the batch was finished")
        t.insert("serving_tanks", {"batch_id": b["id_batch"], "prod_event_id": ev, "vessel": vessel, "filled_l": filled, "remaining_l": left, "filled_date": day_, "notes": notes, "created_by": t.user,
                                   "levels": json.dumps({"levels": [[f"{today():%Y-%m-%d}", left]]}) if left < filled - 1e-6 else ""})
        t.update("production_batches", b["id_batch"], {"current_vessel": "", "volume_remaining_l": 0, "loss_l": max(num(b["loss_l"]) - back, 0)})
        mark_in_use(t, vessel)
    return back


def serving_row(t, x, vessel):
    """O enchimento atual do tanque, travado. Lotes da versão antiga ganham o seu registro aqui."""
    if not x["fill"]:
        i = t.insert("serving_tanks", {"batch_id": x["id_batch"], "vessel": vessel, "filled_l": x["volume"], "remaining_l": x["volume"], "filled_date": x["since"], "created_by": t.user})
        t.update("production_batches", x["id_batch"], {"current_vessel": "", "volume_remaining_l": 0})
        return i, t.get("serving_tanks", i)
    r = t.get("serving_tanks", x["fill"])
    if not pd.isna(pd.to_datetime(r.get("emptied_date"), errors="coerce")):
        raise UserError("This tank was already marked as empty.")
    return x["fill"], r


def set_level(x, vessel, left, day_):
    """Anota quantos litros restam no tanque de serviço."""
    with tx() as t:
        i, r = serving_row(t, x, vessel)
        if left > num(r["filled_l"]) + 1e-6:
            raise UserError(f"Only {fmt(r['filled_l'])} L went into {vessel}.")
        lv = [p for p in meta(r.get("levels")).get("levels", []) if p[0] != f"{day_:%Y-%m-%d}"] + [[f"{day_:%Y-%m-%d}", left]]
        lv.sort()
        if as_date(lv[0][0]) < as_date(r["filled_date"], day_):
            raise UserError("The date is before the tank was filled.")
        t.update("serving_tanks", i, {"remaining_l": lv[-1][1], "levels": json.dumps({"levels": lv})})


def empty_serving(x, vessel, dumped, day_):
    """O tanque acabou: sai de uso e entra na fila de limpeza."""
    with tx() as t:
        i, r = serving_row(t, x, vessel)
        if dumped > num(r["filled_l"]) + 1e-6:
            raise UserError(f"Only {fmt(r['filled_l'])} L went into {vessel}.")
        t.update("serving_tanks", i, {"remaining_l": 0, "dumped_l": dumped, "emptied_date": day_})
        vacate(t, vessel, day_)


def misplaced():
    """Lotes com brew registrado que não estão em tanque nenhum, ou cujo brew ficou pela metade."""
    b, ev = batches(), T("production_events")
    ids = set(ev.loc[ev["event_type"].str.lower() == "brew", "batch_id"])
    return [r for r in b[b["active"]].to_dict("records") if r["id_batch"] in ids and (not r["current_vessel"] or num(r["brewed_volume_l"]) <= 0 or r["stage_name"] == "Planned")]


def place_guess(r):
    """O que o histórico diz sobre o lote: tanque, volume brassado, volume atual, OG e eficiência."""
    ev = batch_events(r["id_batch"])
    brew = ev[ev["event_type"].str.lower() == "brew"].iloc[-1]
    to = [v for v in ev["to_vessel"] if v]
    vol = num(r["brewed_volume_l"]) or num(brew["m"].get("volume_l")) or num(r["planned_volume_l"])
    kg = T("production_keg_runs")
    kegged = float(kg.loc[kg["batch_id"] == r["id_batch"], "beer_volume_l"].sum())
    left = r["volume"] if num(r["brewed_volume_l"]) > 0 else max(vol - kegged - num(r["loss_l"]), 0)
    kinds = [k.lower() for k in ev["event_type"]]
    stage = "Kegging" if "kegging" in kinds else "Conditioning" if "conditioning" in kinds else "Fermenting"
    used = T("production_consumptions")
    used = used[(used["batch_id"] == r["id_batch"]) & used["meta"].str.contains(r'"event"\s*:\s*"Brew"', regex=True)]["ingredient_name"].map(norm)
    missing = [n for n in recipe_items(r["recipe_id"])["ingredient_name"] if norm(n) not in set(used)]
    return {"vessel": tank_name(to[-1]) if to else "", "brewed": vol, "left": left, "og": num(r["og"]) or num(brew["m"].get("og")), "eff": num(r["efficiency"]) or num(brew["m"].get("efficiency")), "stage": stage, "missing": missing}


def place_in_tank(r, vessel, left, g):
    """Conserta o lote: põe no tanque e completa os dados do brew. Não mexe no estoque."""
    if not vessel:
        raise UserError("Choose the tank.")
    if left <= 0:
        raise UserError("Enter how much beer is in the tank.")
    with tx() as t:
        b = fresh_batch(t, r)
        claim_vessel(t, vessel, b["id_batch"])
        log_event(t, b, "Tank correction", now(), {"volume_l": left}, to=vessel, notes="Placed in the tank by hand")
        t.update("production_batches", b["id_batch"], {"current_vessel": vessel, "volume_remaining_l": left, "brewed_volume_l": max(g["brewed"], left), "og": g["og"] or None, "efficiency": g["eff"] or None,
                                                       "status": "In Progress", "stage": g["stage"] if r["stage_name"] == "Planned" else r["stage"]})
        mark_in_use(t, vessel)


def capacity_ok(cap, vol):
    cap = num(cap)
    if 0 < cap <= 60 and vol >= cap * 10:
        cap *= 100  # capacidade cadastrada em hL
    return cap <= 0 or vol <= cap * 1.0 + 1e-6


STATE = ["status", "stage", "current_vessel", "volume_remaining_l", "brewed_volume_l", "og", "efficiency", "loss_l", "finished_date", "planned_end"]


def snapshot(b):
    """Estado do lote antes da ação, guardado no evento para poder desfazer."""
    return {k: (str(b[k])[:10] if k in {"finished_date", "planned_end"} and txt(b.get(k)) else (None if txt(b.get(k)) == "" and k not in {"current_vessel"} else b[k])) for k in STATE}


def log_event(t, b, kind, day, extra=None, to=None, notes="", undo=True):
    m = {"action": kind, **(extra or {})}
    if undo:
        m["prev"] = snapshot(b)
    return t.insert("production_events", {"batch_id": b["id_batch"], "event_type": kind, "event_date": day, "from_vessel": b["current_vessel"], "to_vessel": b["current_vessel"] if to is None else to,
                                          "notes": notes, "created_by": t.user, "meta": json.dumps(m, ensure_ascii=False, default=str)})


def fresh_batch(t, b):
    """Relê o lote dentro da transação, para não trabalhar com dados velhos."""
    cur = t.get("production_batches", b["id_batch"])
    if txt(cur.get("status")).lower() in CLOSED:
        raise UserError("This batch is already closed. Refresh the page.")
    return {**b, **{k: cur.get(k) for k in STATE}, "current_vessel": txt(cur.get("current_vessel")), "volume": num(cur.get("volume_remaining_l"), num(cur.get("planned_volume_l")))}


def newest_back(receipts, stock):
    """O que sobra no estoque é o que entrou por último (primeiro a entrar, primeiro a sair).

    receipts: [(referência, quantidade)] do mais antigo ao mais novo. Devolve o que ainda está lá, do mais antigo ao mais novo.
    """
    left, out = max(stock, 0.0), []
    for ref, q in reversed(receipts):
        if left <= 1e-9:
            break
        out.append([ref, min(q, left)])
        left -= min(q, left)
    if left > 1e-9:
        out.append(["", left])
    return out[::-1]


def take(pool, qty):
    """Retira qty da lista de lotes, começando pelo mais antigo. Altera a lista."""
    out = []
    while qty > 1e-9 and pool:
        q = min(pool[0][1], qty)
        out.append([pool[0][0], round(q, 4)])
        pool[0][1] -= q
        qty -= q
        if pool[0][1] <= 1e-9:
            pool.pop(0)
    return out + ([["", round(qty, 4)]] if qty > 1e-9 else [])


def lots_on_hand(r):
    """Lotes do ingrediente que ainda estão no estoque. Sem número de lote, usa o número do pedido."""
    p = purchases_flat()
    p = p[(p["transaction_type"] == "Purchase") & (p["ingredient"].map(norm) == norm(r["name"]))].sort_values("date", kind="stable")
    rec = []
    for x in p.to_dict("records"):
        q = convert(num(x["quantity"]), x["unit"], r["unit"])
        if q and q > 0:
            no = txt(x.get("order_number"))
            rec.append((txt(x.get("lot_number")) or (f"order {no}" if no else f"{x['supplier']} {day(x['date'])}".strip()), q))
    return newest_back(rec, r["stock"])


def fg_replay(cid, warehouse):
    """Refaz a história de um produto num depósito, do primeiro que entra ao primeiro que sai.

    Devolve (estoque por lote de cerveja, saídas com o lote). Movimentos antigos, sem lote gravado, recebem o lote estimado.
    """
    inv = T("composite_inventory")
    inv = inv[(inv["composite_id"] == sid(cid)) & (inv["warehouse"].replace("", "Main") == (warehouse or "Main"))].sort_values("movement_date", kind="stable")
    ev = T("production_events").set_index("id_prod_event")["batch_id"].to_dict()
    kg = T("production_keg_runs")
    pool, outs, debt = [], [], 0.0
    for x in inv.to_dict("records"):
        b, q = x["batch_id"] or ev.get(x["prod_event_id"], ""), num(x["quantity_units"])
        if q > 0:
            if not b and x["reason"] == "Kegging":  # gravado pela versão antiga, sem o lote
                m = kg[(kg["composite_id"] == x["composite_id"]) & (kg["units_produced"] == q) & (kg["warehouse"] == x["warehouse"])]
                b = m.iloc[-1]["batch_id"] if len(m) else ""
            pay = min(q, debt)
            debt -= pay
            if q - pay > 1e-9:
                pool.append([b, q - pay])
        elif q < 0:
            mine = next((p for p in pool if p[0] == b and p[1] >= -q - 1e-9), None) if b else None
            if mine:
                mine[1] += q
                pool = [p for p in pool if p[1] > 1e-9]
                got = [[b, -q]]
            else:
                debt += max(-q - sum(p[1] for p in pool), 0)
                got = take(pool, -q)
                got = [[b, -q]] if b else got
            outs += [{**x, "batch": g, "units": u, "estimated": not x["batch_id"]} for g, u in got]
    return pool, outs


def fg_batches(cid, warehouse):
    return [list(p) for p in fg_replay(cid, warehouse)[0]]


def consume(t, b, ev, kind, lines, allow=False, day=None):
    """Baixa os ingredientes do estoque e registra o custo no lote."""
    need_ = {}
    for x in lines:
        r = x["row"]
        x["sq"] = to_stock(x["qty"], x.get("unit") or r["unit"], r["unit"], r["name"])
        n = need_.setdefault(r["id_ingredient"], [r, 0.0])
        n[1] += x["sq"]
    check_stock(t, [tuple(v) for v in need_.values()], allow)
    pool = {}
    for x in lines:
        x["lots"] = take(pool.setdefault(x["row"]["id_ingredient"], lots_on_hand(x["row"])), x["sq"])
    move_stock(t, [(x["row"], -x["sq"]) for x in lines], reason=kind, destination=f"Batch #{b['id_batch']} ({kind})", ref_table="production_events", ref_id=ev,
               batch_id=b["id_batch"], prod_event_id=ev, movement_date=day)
    t.insert_many("production_consumptions", [{"batch_id": b["id_batch"], "prod_event_id": ev, "ingredient_id": x["row"]["id_ingredient"], "ingredient_name": x["row"]["name"], "quantity": x["sq"],
                                               "unit": x["row"]["unit"], "unit_cost": x["row"]["cost"], "total_cost": x["sq"] * x["row"]["cost"],
                                               "lot_number": "; ".join(dict.fromkeys(n for n, _ in x["lots"] if n)), "meta": json.dumps({"event": kind, "lots": x["lots"]}, ensure_ascii=False)} for x in lines])
    return sum(x["sq"] * x["row"]["cost"] for x in lines)


def vacate(t, vessel, day):
    """Tanque esvaziado entra na fila de limpeza."""
    eq = T("equipment")
    for i in eq.loc[eq["name"] == tank_name(vessel), "id_equipment"] if vessel else []:
        t.update("equipment", i, {"status": "Cleaning", "cleaning_due": day})


def record_brew(b, day, vol, og, eff, vessel, notes, lines, allow):
    if vol <= 0:
        raise UserError("Enter the brewed volume.")
    if not vessel:
        raise UserError("Choose a fermenter.")
    with tx() as t:
        b = fresh_batch(t, b)
        if t.rows("SELECT 1 FROM production_events WHERE batch_id = :b AND LOWER(event_type) = 'brew'", b=int(b["id_batch"])):
            raise UserError("This batch already has a brew recorded.")
        claim_vessel(t, vessel, b["id_batch"])
        ev = log_event(t, b, "Brew", day, {"og": og, "efficiency": eff, "volume_l": vol}, to=vessel, notes=notes)
        cost = consume(t, b, ev, "Brew", lines, allow, day)
        t.update("production_batches", b["id_batch"], {"status": "In Progress", "stage": "Fermenting", "current_vessel": vessel, "volume_remaining_l": vol, "brewed_volume_l": vol, "og": og, "efficiency": eff, **shift_end(b, day)})
        mark_in_use(t, vessel)
    return cost


def shift_end(b, day_):
    """Brassou em outro dia: a saída prevista do tanque anda junto."""
    p, e = as_date(b.get("planned_date")), as_date(b.get("planned_end"))
    return {"planned_end": as_date(day_) + (e - p)} if p and e else {}


def is_serving(vessel):
    eq = T("equipment")
    return eq.loc[eq["name"] == tank_name(vessel), "type"].str.contains("serv", case=False).any()


def blocked():
    """Tanques que não podem receber cerveja agora."""
    return {k: v for k, v in holding().items() if v["active"] or v["fill"] or is_serving(k)}


def claim_vessel(t, vessel, bid):
    q = "SELECT batch_code FROM production_batches WHERE REPLACE(LOWER(current_vessel), ' ', '') = REPLACE(LOWER(:v), ' ', '') AND LOWER(COALESCE(status, '')) NOT IN ('completed', 'cancelled', 'canceled', 'done', 'finished') AND "
    if t.rows(q + t.db.pk["production_batches"] + " <> :b", v=vessel, b=t.db.key("production_batches", bid)):
        raise UserError(f"{vessel} is already in use by another batch.")
    held = serving().get(tank_name(vessel))
    if t.rows("SELECT 1 FROM serving_tanks WHERE emptied_date IS NULL AND REPLACE(LOWER(vessel), ' ', '') = REPLACE(LOWER(:v), ' ', '')", v=vessel) or (held and not held["fill"] and is_serving(vessel) and held["id_batch"] != sid(bid)):
        raise UserError(f"{vessel} still holds {held['recipe_name'] if held else 'beer'}. Mark it as empty in Production, Serving.")


def mark_in_use(t, vessel):
    eq = T("equipment")
    for i in eq.loc[eq["name"] == vessel, "id_equipment"]:
        t.update("equipment", i, {"status": "In Use", "cleaning_due": None})


def record_addition(b, kind, day, notes, lines):
    if not lines:
        raise UserError("Add at least one ingredient with a quantity.")
    with tx() as t:
        b = fresh_batch(t, b)
        ev = log_event(t, b, kind, day, notes=notes)
        return consume(t, b, ev, kind, lines, day=day)


def record_transfer(b, day, to, loss, notes):
    if not to:
        raise UserError("Choose the destination tank.")
    with tx() as t:
        b = fresh_batch(t, b)
        if loss > b["volume"]:
            raise UserError("The loss can't be larger than the volume in the tank.")
        claim_vessel(t, to, b["id_batch"])
        log_event(t, b, "Transfer", day, {"loss_l": loss}, to=to, notes=notes)
        t.update("production_batches", b["id_batch"], {"current_vessel": to, "volume_remaining_l": b["volume"] - loss, "loss_l": num(b["loss_l"]) + loss})
        vacate(t, b["current_vessel"], day)
        mark_in_use(t, to)


def product_bom(cid):
    """(litros por unidade, [(nome, quantidade, unidade, tipo)])."""
    it = T("composite_product_items")
    it = it[it["composite_id"] == sid(cid)]
    beer = it["component_type"].str.lower() == "beer"
    p = T("composite_products").set_index("id_composite")
    liters = float(it.loc[beer, "quantity"].sum()) or (num(p.loc[cid, "beer_liters_per_unit"]) if cid in p.index else 0)
    return liters, [(r["component_name"], num(r["quantity"]), r["unit"], r["component_type"]) for r in it[~beer].to_dict("records")]


def kegging_plan(b, cid, units):
    """Calcula volume, embalagens e custo por unidade, sem gravar nada."""
    liters, comps = product_bom(cid)
    idx, lines, unknown = ing_index(), [], []
    for name, q, unit, _ in comps:
        r = idx.get(norm(name))
        if r:
            lines.append({"row": r, "qty": q * units, "unit": unit or r["unit"]})
        else:
            unknown.append(name)
    beer_cost, _ = batch_cost(b["id_batch"])
    per_l = beer_cost / num(b["brewed_volume_l"]) if num(b["brewed_volume_l"]) > 0 else 0
    pack = sum((convert(x["qty"], x["unit"], x["row"]["unit"]) or 0) * x["row"]["cost"] for x in lines)
    total = per_l * liters * units + pack
    return {"liters": liters * units, "per_unit_l": liters, "lines": lines, "unknown": unknown, "total": total, "unit_cost": total / units if units else 0}


def record_kegging(b, day, product, units, warehouse, notes):
    cid = product["id_composite"]
    with tx() as t:
        b = fresh_batch(t, b)
        p = kegging_plan(b, cid, units)
        if p["per_unit_l"] <= 0:
            raise UserError("This product has no beer volume per unit. Edit it in Products first.")
        if p["liters"] > b["volume"] + 1e-6:
            raise UserError(f"{fmt(units)} units need {fmt(p['liters'])} L, but the tank has {fmt(b['volume'])} L.")
        ev = log_event(t, b, "Kegging", day, {"composite_id": cid, "composite_name": product["name"], "units": units, "liters": p["liters"]}, notes=notes)
        consume(t, b, ev, "Kegging", p["lines"], day=day)
        cur = product["price_currency"] or CUR
        t.insert("composite_inventory", {"composite_id": cid, "composite_name": product["name"], "warehouse": warehouse, "quantity_units": units, "movement_date": day, "reason": "Kegging",
                                         "unit_cost": p["unit_cost"], "total_cost": p["total"], "currency": cur, "notes": notes, "prod_event_id": ev, "batch_id": b["id_batch"]})
        t.insert("production_keg_runs", {"batch_id": b["id_batch"], "prod_event_id": ev, "product_name": b["recipe_name"], "beer_volume_l": p["liters"], "keg_size_l": p["per_unit_l"], "keg_count": int(units), "warehouse": warehouse,
                                         "actual_cost": p["total"], "composite_id": cid, "composite_name": product["name"], "units_produced": units, "output_unit": product["output_unit"] or "unit", "notes": notes})
        t.update("composite_products", cid, {"kegging_unit_cost": p["unit_cost"], "unit_price_source": "kegging", "last_unit_price_update": now()})
        left = b["volume"] - p["liters"]
        t.update("production_batches", b["id_batch"], {"volume_remaining_l": max(left, 0), "stage": "Kegging" if left > 1e-6 else "Ready to Finish", "status": "In Progress"})
    return p


FINISH = {"loss": "Write it off as loss", "keep": "Keep it in the tank, only record a loss"}


def record_finish(b, day, mode, loss, notes):
    with tx() as t:
        b = fresh_batch(t, b)
        rem = b["volume"]
        loss = rem if mode == "loss" else loss
        if loss > rem + 1e-6:
            raise UserError("The loss can't be larger than the volume in the tank.")
        if mode == "keep":
            if loss <= 0:
                raise UserError("Enter the volume lost.")
            log_event(t, b, "Loss", day, {"loss_l": loss}, notes=notes)
            t.update("production_batches", b["id_batch"], {"loss_l": num(b["loss_l"]) + loss, "volume_remaining_l": rem - loss})
            return
        log_event(t, b, "Finish Batch", day, {"loss_l": loss, "remaining_action": mode}, to="", notes=notes)
        t.update("production_batches", b["id_batch"], {"loss_l": num(b["loss_l"]) + loss, "volume_remaining_l": rem - loss, "finished_date": day, "status": "Completed", "stage": "Completed",
                                                       "current_vessel": ""})
        vacate(t, b["current_vessel"], day)


def undo_info(bid):
    """Última ação do lote que pode ser desfeita, ou None. Leituras não contam."""
    ev = batch_events(bid)
    ev = ev[ev["event_type"].str.lower() != "reading"]
    if ev.empty:
        return None
    last = ev.assign(n=pd.to_numeric(ev["id_prod_event"], errors="coerce")).sort_values("n").iloc[-1]
    if "prev" not in last["m"] and (last["event_type"].lower() != "brew" or len(ev) > 1):
        return None  # gravada pela versão antiga, sem o estado anterior
    return last


def undo_last(b):
    ev = undo_info(b["id_batch"])
    if ev is None:
        raise UserError("There is nothing to undo on this batch.")
    eid, kind = ev["id_prod_event"], ev["event_type"]
    prev = ev["m"].get("prev") or {"status": "Planned", "stage": "Production Order", "current_vessel": "", "volume_remaining_l": num(b["planned_volume_l"]) or None, "brewed_volume_l": None, "og": None, "efficiency": None}
    with tx() as t:
        t.get("production_batches", b["id_batch"])
        if not t.rows(f"SELECT 1 FROM production_events WHERE {t.db.pk['production_events']} = :e", e=int(eid)):
            raise UserError("This action was already undone.")
        if kind == "Serving":
            for r in t.rows("SELECT vessel, filled_l, remaining_l, emptied_date FROM serving_tanks WHERE prod_event_id = :e", e=int(eid)):
                if r["emptied_date"] is not None or num(r["remaining_l"]) < num(r["filled_l"]) - 1e-6:
                    raise UserError(f"Beer was already served from {r['vessel']}, so this can't be undone.")
                eq = T("equipment")
                for i in eq.loc[eq["name"] == tank_name(r["vessel"]), "id_equipment"]:
                    t.update("equipment", i, {"status": "Empty"})
            t.delete_where("serving_tanks", "prod_event_id", eid)
        if prev.get("current_vessel"):
            claim_vessel(t, prev["current_vessel"], b["id_batch"])
        if kind == "Kegging":
            inv = t.rows("SELECT composite_id, warehouse, quantity_units FROM composite_inventory WHERE prod_event_id = :e", e=int(eid))
            for r in inv:
                have = num(t.rows("SELECT SUM(quantity_units) AS q FROM composite_inventory WHERE composite_id = :c AND warehouse = :w", c=r["composite_id"], w=r["warehouse"])[0]["q"])
                if have + 1e-9 < num(r["quantity_units"]):
                    raise UserError("Some of these units already left the warehouse, so this kegging can't be undone.")
            t.delete_where("composite_inventory", "prod_event_id", eid)
            t.delete_where("production_keg_runs", "prod_event_id", eid)
        # O histórico de estoque é a fonte da verdade: devolve exatamente o que saiu
        idx, ids = ing_index(), ing_ids()
        mv = t.rows("SELECT ingredient_id, ingredient_name, SUM(delta_qty) AS d FROM stock_movements WHERE prod_event_id = :e GROUP BY ingredient_id, ingredient_name", e=int(eid))
        lost = [r["ingredient_name"] for r in mv if not ing_row(r["ingredient_name"], r["ingredient_id"], idx, ids)]
        if lost:
            raise UserError("These ingredients no longer exist, so the stock can't be returned: " + ", ".join(lost))
        move_stock(t, [(ing_row(r["ingredient_name"], r["ingredient_id"], idx, ids), -num(r["d"])) for r in mv], reason=f"Undo {kind}", source=f"Batch #{b['id_batch']} (undo)", destination="Inventory", batch_id=b["id_batch"],
                   ref_table="production_batches", ref_id=b["id_batch"])
        t.delete_where("production_consumptions", "prod_event_id", eid)
        t.delete("production_events", eid)
        t.update("production_batches", b["id_batch"], prev)
        if b["current_vessel"] and b["current_vessel"] != prev.get("current_vessel"):
            eq = T("equipment")
            for i in eq.loc[eq["name"] == b["current_vessel"], "id_equipment"]:
                t.update("equipment", i, {"status": "Empty"})
        if prev.get("current_vessel"):
            mark_in_use(t, prev["current_vessel"])
    return kind


# ---------- Planejamento ----------
DEFAULT_DAYS = 21


def brew_dates():
    ev = T("production_events")
    return ev[ev["event_type"].str.lower() == "brew"].drop_duplicates("batch_id", keep="last").set_index("batch_id")["event_date"].dropna().to_dict()


def tank_days(rid):
    """Dias em tanque: o valor da receita; senão, a mediana dos lotes prontos; senão, 21."""
    r = T("recipes")
    own = num(r.loc[r["id_recipe"] == rid, "tank_days"].max())
    if own > 0:
        return int(own)
    b, d = T("production_batches"), brew_dates()
    b = b[(b["recipe_id"] == rid) & b["status"].str.lower().isin(DONE) & b["finished_date"].notna()]
    x = [(f - d[i].normalize()).days for i, f in zip(b["id_batch"], b["finished_date"]) if i in d]
    x = sorted(v for v in x if 0 < v < 400)
    return int(x[len(x) // 2]) if x else DEFAULT_DAYS


def vessel_path(bid, first, vessel, ev):
    """Tanques por onde o lote já passou: [(tanque, de, até)], mais o dia em que entrou no atual."""
    e = ev[(ev["batch_id"] == bid) & ev["event_type"].isin(["Brew", "Transfer", "Tank correction"]) & ev["event_date"].notna() & (ev["to_vessel"] != "")].sort_values("event_date", kind="stable")
    stops = []
    for x in e.to_dict("records"):
        d, v = max(as_date(x["event_date"]), first), tank_name(x["to_vessel"])
        if not stops and x["event_type"] == "Transfer" and txt(x["from_vessel"]):
            stops.append((tank_name(x["from_vessel"]), first))
        if not stops or stops[-1][0] != v:
            stops.append((v, d))
    if not stops or stops[-1][0] != vessel:
        return [], first
    return [(v, d, stops[i + 1][1]) for i, (v, d) in enumerate(stops[:-1]) if stops[i + 1][1] > d], stops[-1][1]


def schedule():
    """Ocupação dos tanques: [{id, name, vessel, start, end, planned, late, volume, brewed, path}].

    start é a entrada no tanque atual. brewed é o dia do brew: o ciclo da cerveja conta daí, e uma transferência não o reinicia.
    """
    out, brew = [], brew_dates()
    ev = T("production_events")
    for r in batches().query("active").to_dict("records"):
        done = r["id_batch"] in brew or r["current_vessel"] != ""
        v = tank_name(r["current_vessel"] if done else r["planned_vessel"])
        start = as_date(brew.get(r["id_batch"])) or as_date(r["planned_date"], today())
        end = as_date(r["planned_end"]) or start + timedelta(days=tank_days(r["recipe_id"]))
        if done:
            brewed = start
            path, start = vessel_path(r["id_batch"], brewed, v, ev)
        else:
            shift = max((today() - start).days, 0)  # brew atrasado só pode começar hoje
            start, end = start + timedelta(days=shift), end + timedelta(days=shift)
            brewed, path = None, []
        out.append({"id": r["id_batch"], "name": r["recipe_name"], "label": r["label"], "recipe_id": r["recipe_id"], "vessel": v, "start": start, "end": max(end, today() + timedelta(days=1), start + timedelta(days=1)), "due": end,
                    "planned": not done, "late": done and end < today(), "volume": r["volume"], "brewed": brewed, "path": path, "stage": r["stage_name"]})
    return out


def serving_plan():
    """Tanques de serviço na agenda: ocupados até o dia em que devem acabar."""
    out = []
    for v, x in serving().items():
        if not x["fill"] and not is_serving(v):
            continue
        end = runs_out(x)
        out.append({"id": f"s{x['fill'] or x['id_batch']}", "name": x["recipe_name"], "label": x["label"], "recipe_id": x["recipe_id"], "vessel": v, "start": x["since"], "end": max(end or today(), today()) + timedelta(days=1), "due": end or today(), "planned": False, "late": False, "volume": x["volume"], "serving": True})
    return out


def clashes(plan=None):
    """Pares de lotes que querem o mesmo tanque ao mesmo tempo."""
    p = sorted((x for x in (plan or schedule() + serving_plan()) if x["vessel"]), key=lambda x: (x["vessel"], x["start"]))
    return [(a, b) for i, a in enumerate(p) for b in p[i + 1:] if a["vessel"] == b["vessel"] and b["start"] < a["end"] and a["start"] < b["end"]]


def free_tanks(vol, start, days, skip=None):
    """Fermentadores onde o lote cabe, com o primeiro dia livre a partir de start: [(dia, tanque, capacidade)]."""
    plan, out = [x for x in schedule() + serving_plan() if x["id"] != skip], []
    tk = tanks()
    fv = tk[tk["type"].str.contains("ferment|unitank", case=False, regex=True)]
    for e in (fv if len(fv) else tk).to_dict("records"):
        if not capacity_ok(e["capacity_liters"], vol) or e["status"] in {"Maintenance", "Out of Service"}:
            continue
        d = start
        for x in sorted((x for x in plan if x["vessel"] == e["name"]), key=lambda x: x["start"]):
            if x["start"] < d + timedelta(days=days) and d < x["end"]:
                d = x["end"]
        out.append((d, e["name"], num(e["capacity_liters"])))
    return sorted(out, key=lambda x: (x[0], x[2], x[1]))


def materials_plan(days=60):
    """O que os lotes planejados vão consumir, contra o estoque e os pedidos a caminho (o MRP dos sistemas de cervejaria).

    Devolve (tabela por ingrediente, nomes sem cadastro, faltas por lote).
    """
    idx, by, lim, plan = ing_index(), ing_ids(), today() + timedelta(days=days), schedule()
    vols = T("recipes").set_index("id_recipe")["batch_volume"].to_dict()
    use, unknown = {}, set()
    for x in plan:
        if not x["planned"] or x["start"] > lim:
            continue
        k = x["volume"] / vols[x["recipe_id"]] if num(vols.get(x["recipe_id"])) > 0 else 1
        for it in recipe_items(x["recipe_id"]).to_dict("records"):
            r = by.get(it["ing"])
            q = convert(num(it["quantity"]) * k, it["unit"], r["unit"]) if r else None
            if q is None:
                unknown.add(it["ingredient_name"])
            elif q > 0:
                use.setdefault(r["id_ingredient"], []).append((x["start"], 1, -q, x["label"]))
    prod, runs = T("composite_products"), T("production_keg_runs")
    for x in plan:
        if x["end"] > lim or x["volume"] <= 0:
            continue
        p = prod[(prod["recipe_id"] == x["recipe_id"]) & (prod["status"].str.lower() != "inactive")]
        if p.empty:
            continue
        last = runs[runs["composite_id"].isin(p["id_composite"])]
        cid = last.iloc[-1]["composite_id"] if len(last) else p.iloc[0]["id_composite"]
        liters, comps = product_bom(cid)
        n = int(x["volume"] * 0.95 // liters) if liters else 0
        for name, q, u, _ in comps:
            r = idx.get(norm(name))
            v = convert(q * n, u, r["unit"]) if r else None
            if v:
                use.setdefault(r["id_ingredient"], []).append((x["end"], 1, -v, x["label"]))
    come = {}
    for o in open_orders().to_dict("records"):
        r = idx.get(norm(o["ingredient"]))
        if r:
            come.setdefault(r["id_ingredient"], []).append((max(as_date(o["expected_date"], today() + timedelta(days=7)), today()), 0, convert(num(o["quantity"]), o["unit"], r["unit"]) or 0, ""))
    lead = {i: num(v, 7) if num(v) > 0 else 7 for i, v in T("suppliers").set_index("id_supplier")["lead_days"].items()}
    rows, missing = [], {}
    for i, ev in use.items():
        r, bal, first = by[i], by[i]["stock"], None
        for d, _, q, lab in sorted(ev + come.get(i, []), key=lambda x: (x[0], x[1])):
            bal += q
            if bal < -1e-9 and q < 0:
                first = first or d
                missing.setdefault(lab, []).append(r["name"])
        inc = sum(x[2] for x in come.get(i, []))
        end = r["stock"] + inc + sum(x[2] for x in ev)
        buy = r["low_stock_threshold"] - end if end < -1e-9 else 0.0
        state = "Buy" if buy else "Arrives too late" if first else "On order" if inc else "Enough"
        rows.append({"id": i, "name": r["name"], "supplier": r["supplier_name"], "stock": r["stock"], "unit": r["unit"], "need": -sum(x[2] for x in ev), "incoming": inc, "after": end, "state": state, "short_on": pd.Timestamp(first) if first else pd.NaT,
                     "order_by": pd.Timestamp(first - timedelta(days=int(lead.get(r["supplier_id"], 7)))) if buy and first else pd.NaT, "buy": buy, "cost": buy * r["cost"], "batches": ", ".join(dict.fromkeys(x[3] for x in ev))})
    df = pd.DataFrame(rows, columns=["id", "name", "supplier", "stock", "unit", "need", "incoming", "after", "state", "short_on", "order_by", "buy", "cost", "batches"])
    return df.sort_values(["order_by", "name"], na_position="last"), sorted(unknown), missing


def reschedule(r, start, days, vessel):
    """Muda a data, o tanque e a duração de um brew planejado."""
    if days <= 0:
        raise UserError("Enter how many days it stays in the tank.")
    with tx() as t:
        fresh_batch(t, r)
        t.update("production_batches", r["id_batch"], {"planned_date": start, "planned_vessel": vessel or "", "planned_end": start + timedelta(days=int(days))})
        move_production_event(t, r["id_batch"], start)


def move_production_event(t, bid, d):
    t.touched.add("calendar_events")
    t.c.execute(text("UPDATE calendar_events SET start_date = :d, end_date = :d WHERE batch_id = :b AND event_type = 'Production'"), {"d": d, "b": bid})


def typical_gravity(rid, skip):
    """Curva mediana de gravidade dos lotes anteriores da mesma receita: {dia: °P}."""
    b, brew = T("production_batches"), brew_dates()
    ids = [i for i in b.loc[(b["recipe_id"] == rid) & (b["id_batch"] != skip), "id_batch"] if i in brew][-10:]
    pts = [(int((t - brew[i]).total_seconds() // 86400), g) for i in ids for t, g in zip(*[readings(i)[c] for c in ("event_date", "gravity")]) if g == g]
    if len(ids) < 2 or not pts:
        return {}
    d = pd.DataFrame(pts, columns=["d", "g"]).groupby("d")["g"].agg(["median", "size"])
    return d.loc[(d["size"] >= 2) & (d.index >= 0), "median"].to_dict()


def attention():
    """O que precisa de uma decisão agora: [(urgente?, texto, página, estado a aplicar)]."""
    out, t0 = [], today()
    for r in misplaced():
        out.append((True, f"{r['label']} was brewed, but " + ("is not in any tank." if not r["current_vessel"] else "the brew was saved only halfway."), "production", {"prod_sec": "Batches", "batch_sel": r["id_batch"]}))
    plan = schedule()
    for a, b in clashes(plan + serving_plan()):
        out.append((True, f"{a['name']} and {b['name']} both need {a['vessel']} from {b['start']:%d %b}.", "planning", {"pl_sec": "Tank plan", "pl_sel": (b if b["planned"] else a)["id"]}))
    missing = materials_plan(30)[2]
    for x in plan:
        if x["planned"] and x["label"] in missing:
            m = missing[x["label"]]
            out.append(((x["start"] - t0).days <= 7, f"{x['name']} on {x['start']:%d %b} is missing {', '.join(m[:3])}{' and ' + str(len(m) - 3) + ' more' if len(m) > 3 else ''}.", "planning", {"pl_sec": "Materials"}))
        if x["planned"] and not x["vessel"]:
            out.append((False, f"{x['name']} on {x['start']:%d %b} has no tank chosen.", "planning", {"pl_sec": "Tank plan", "pl_sel": x["id"]}))
        if x["late"]:
            out.append((False, f"{x['name']} should have left {x['vessel'] or 'the tank'} on {x['due']:%d %b}.", "production", {"prod_sec": "Batches", "batch_sel": x["id"]}))
    for v, x in serving().items():
        e = runs_out(x)
        if e and (e - t0).days <= 3:
            out.append((False, f"{x['recipe_name']} in {v} runs out about {e:%d %b}.", "production", {"prod_sec": "Serving", "sv_sel": v}))
    fg = T("recipes").set_index("id_recipe")["fg"].to_dict()
    for r in batches().query("active and stage == 'Fermenting'").to_dict("records"):
        rd = readings(r["id_batch"])
        g = rd[rd["gravity"].notna()]
        last = as_date(rd["event_date"].max())
        if last is None or (t0 - last).days > 3:
            out.append((False, f"{r['recipe_name']} in {r['current_vessel'] or 'no tank'} has no reading " + (f"for {(t0 - last).days} days." if last else "yet."), "production", {"prod_sec": "Batches", "batch_sel": r["id_batch"], "batch_sec": "Add action"}))
        elif len(g) >= 2:
            near_ = g[g["event_date"] <= g["event_date"].iloc[-1] - pd.Timedelta(days=2)]
            if len(near_) and abs(near_["gravity"].iloc[-1] - g["gravity"].iloc[-1]) <= 0.1:
                target = num(fg.get(r["recipe_id"]))
                ok_ = target <= 0 or g["gravity"].iloc[-1] <= target + 0.3
                out.append((not ok_, f"{r['recipe_name']} stopped at {fmt(g['gravity'].iloc[-1], 1)} °P" + (", its target. It can move on." if ok_ else f", above the {fmt(target, 1)} °P target."), "production", {"prod_sec": "Batches", "batch_sel": r["id_batch"]}))
    o = open_orders()
    for r in o[o["expected_date"].notna() & (o["expected_date"] < pd.Timestamp(t0))].drop_duplicates("id_purchase_order").to_dict("records"):
        out.append((True, f"The order from {r['supplier']} was due on {as_date(r['expected_date']):%d %b} and hasn't been received.", "purchases", {"pur_sec": "On order", "oo_sel": r["id_purchase_order"]}))
    neg = ingredients().query("stock < 0")["name"].tolist()
    if neg:
        out.append((False, f"Negative stock: {', '.join(neg[:4])}{' and more' if len(neg) > 4 else ''}. Count {'it' if len(neg) == 1 else 'them'}.", "ingredients", {"ing_sec": "Adjust stock"}))
    return sorted(out, key=lambda x: not x[0])


# ---------- Rastreio ----------
def trace_forward(bids):
    """Para onde foi a cerveja destes lotes: (entregas a clientes, estoque atual)."""
    inv = T("composite_inventory")
    so, cu = T("sales_orders").set_index("id_sales_order"), T("customers").set_index("id_customer")
    sent, live = [], []
    for c, w in inv[["composite_id", "warehouse"]].replace({"warehouse": {"": "Main"}}).drop_duplicates().itertuples(index=False):
        pool, outs = fg_replay(c, w)
        name = inv.loc[inv["composite_id"] == c, "composite_name"].iloc[-1]
        live += [{"batch": b, "product": name, "warehouse": w, "units": u} for b, u in pool if b in bids]
        for x in outs:
            if x["batch"] not in bids or not x["sales_order_id"]:
                continue
            o = so.loc[x["sales_order_id"]].to_dict() if x["sales_order_id"] in so.index else {}
            if txt(o.get("status")).lower() in {"cancelled", "canceled"}:
                continue
            k = cu.loc[o["customer_id"]].to_dict() if o.get("customer_id") in cu.index else {}
            sent.append({"customer": o.get("customer_name", ""), "product": name, "units": x["units"], "date": o.get("fulfilled_date"), "order": o.get("order_no", ""), "batch": x["batch"], "how": "Estimated" if x["estimated"] else "Recorded", "email": k.get("email", ""), "phone": k.get("phone", "")})
    sent = pd.DataFrame(sent, columns=["customer", "product", "units", "date", "order", "batch", "how", "email", "phone"])
    sent = sent.groupby([c for c in sent.columns if c != "units"], as_index=False, dropna=False)["units"].sum()[list(sent.columns)] if len(sent) else sent
    live = pd.DataFrame(live, columns=["batch", "product", "warehouse", "units"])
    return sent.sort_values(["customer", "date"]), live.groupby(["batch", "product", "warehouse"], as_index=False)["units"].sum()


def lot_receipts(name):
    """Entradas de um ingrediente: [{lot, date, supplier, order, qty, unit, expiry}]. Sem número de lote, vale o número do pedido."""
    p = purchases_flat()
    p = p[(p["transaction_type"] == "Purchase") & (p["ingredient"].map(norm) == norm(name))].sort_values("date", kind="stable")
    out = []
    for x in p.to_dict("records"):
        no = txt(x.get("order_number"))
        out.append({"lot": txt(x.get("lot_number")) or (f"order {no}" if no else f"{txt(x['supplier'])} {day(x['date'])}".strip()), "date": x["date"], "supplier": txt(x["supplier"]), "order": no, "qty": num(x["quantity"]), "unit": x["unit"], "expiry": x.get("expiry_date")})
    return out


def lot_users(name, lot):
    """Lotes de cerveja que usaram um lote de ingrediente. Uso antigo, sem lote gravado, entra como possível."""
    since = min((as_date(x["date"]) for x in lot_receipts(name) if x["lot"] == lot and as_date(x["date"])), default=None)
    cs = T("production_consumptions")
    cs = cs[cs["ingredient_name"].map(norm) == norm(name)]
    when = T("production_events").set_index("id_prod_event")["event_date"].to_dict()
    lab = batches().set_index("id_batch")["label"].to_dict()
    out = {}
    for x in cs.to_dict("records"):
        lots = meta(x["meta"]).get("lots")
        d = as_date(when.get(x["prod_event_id"])) or as_date(x["created_date"])
        q = sum(num(u) for n, u in lots if n == lot) if lots else (num(x["quantity"]) if since is None or (d and d >= since) else 0)
        if q > 0:
            k = (x["batch_id"], "Recorded" if lots else "Possible")
            r = out.setdefault(k, {"batch": x["batch_id"], "label": lab.get(x["batch_id"], f"#{x['batch_id']}"), "qty": 0.0, "unit": x["unit"], "date": d, "how": k[1]})
            r["qty"] += q
    return pd.DataFrame(out.values(), columns=["batch", "label", "qty", "unit", "date", "how"]).sort_values(["how", "date"], ascending=[False, False])


def mass_balance(b):
    """Litros do lote: (brassado, envasado, para serviço, perda, no tanque, sem explicação)."""
    kg = T("production_keg_runs")
    keg = float(kg.loc[kg["batch_id"] == b["id_batch"], "beer_volume_l"].fillna(0).sum())
    f = fills()
    serve = float(f.loc[f["batch_id"] == b["id_batch"], "filled_l"].fillna(0).sum())
    if not serve and not b["active"] and b["status"].lower() == "completed" and b["current_vessel"]:
        serve = num(b["volume_remaining_l"])  # encerrado pela versão antiga
    out = num(b["brewed_volume_l"]), keg, serve, num(b["loss_l"]), num(b["volume"])
    return (*out, out[0] - sum(out[1:]))


def margins(d0, d1):
    """Custo de hoje, preço médio vendido e margem por produto no período."""
    o = between(T("sales_orders"), "order_date", d0, d1)
    o = o[~o["status"].str.lower().isin(["draft", "cancelled", "canceled"])]
    it = T("sales_order_items").merge(o[["id_sales_order", "currency"]], left_on="sales_order_id", right_on="id_sales_order")
    it = it[it["currency"].replace("", CUR) == CUR]
    sold = it.groupby("product_id").agg(q=("quantity", "sum"), v=("line_total", "sum"))
    idx, vols, rows = ing_index(), T("recipes").set_index("id_recipe")["batch_volume"].to_dict(), []
    for p in T("composite_products").to_dict("records"):
        liters, comps = product_bom(p["id_composite"])
        q, v = (num(sold.loc[p["id_composite"], c]) for c in ("q", "v")) if p["id_composite"] in sold.index else (0.0, 0.0)
        if p["status"].lower() == "inactive" and not q:
            continue
        beer, bad = recipe_cost(p["recipe_id"])
        bv = num(vols.get(p["recipe_id"]))
        pack, lost = 0.0, list(bad)
        for n, qt, u, _ in comps:
            r = idx.get(norm(n))
            x = convert(qt, u or r["unit"], r["unit"]) if r else None
            pack += (x or 0) * r["cost"] if r else 0
            lost += [n] if x is None else []
        beer = beer / bv * liters if bv and liters else None
        cost = None if beer is None else beer + pack
        lst = num(p["manual_unit_price"]) if txt(p["price_currency"]) in {"", CUR} else 0
        price = v / q if q else lst
        rows.append({"name": p["name"], "beer": beer, "pack": pack, "cost": cost, "list": lst or None, "price": price or None, "gain": price - cost if price and cost else None, "pct": (price - cost) / price * 100 if price and cost else None, "perl": (price - cost) / liters if price and cost and liters else None,
                     "units": q, "sales": v, "profit": v - cost * q if cost and q else None, "missing": ", ".join(dict.fromkeys(lost))})
    return pd.DataFrame(rows, columns=["name", "beer", "pack", "cost", "list", "price", "gain", "pct", "perl", "units", "sales", "profit", "missing"])


# ---------- Produtos e pedidos ----------
def on_hand():
    """Estoque de produto acabado por depósito e produto."""
    inv = T("composite_inventory")
    inv = inv.assign(quantity_units=inv["quantity_units"].fillna(0))
    inv.loc[inv["warehouse"] == "", "warehouse"] = "Main"
    g = inv.groupby(["composite_id", "warehouse"], as_index=False)["quantity_units"].sum()
    names = T("composite_products")[["id_composite", "name", "output_unit", "manual_unit_price", "kegging_unit_cost", "price_currency"]]
    g = g.merge(names, left_on="composite_id", right_on="id_composite", how="left")
    last = inv.drop_duplicates("composite_id", keep="last").set_index("composite_id")["composite_name"]
    pos = inv[(inv["quantity_units"] > 0) & inv["unit_cost"].notna()]
    avg = (pos["quantity_units"] * pos["unit_cost"]).groupby(pos["composite_id"]).sum() / pos.groupby("composite_id")["quantity_units"].sum() if len(pos) else pd.Series(dtype=float)
    last = last.to_dict()
    g["name"] = pd.Series([txt(n) or last.get(i) or "Unknown product" for n, i in zip(g["name"], g["composite_id"])], index=g.index, dtype=object)
    g["cost"] = lookup(g["composite_id"], avg, float("nan")).fillna(g["kegging_unit_cost"])
    return g.rename(columns={"quantity_units": "units"})


def warehouses():
    d = T("deposits")
    names = d.loc[d["status"].str.lower() != "inactive", "name"].tolist()
    return list(dict.fromkeys([n for n in names if n] + [w for w in T("composite_inventory")["warehouse"].unique() if w])) or ["Main"]


def fg_stock(t, cid, warehouse):
    return num(t.rows("SELECT SUM(quantity_units) AS q FROM composite_inventory WHERE composite_id = :c AND warehouse = :w", c=int(cid), w=warehouse)[0]["q"])


def save_product(cid, d, liters, comps):
    d = {**d, "name": d["name"].strip(), "beer_liters_per_unit": liters}
    if not d["name"]:
        raise UserError("Give the product a name.")
    if not d["recipe_id"]:
        raise UserError("Choose the beer in this product.")
    if liters <= 0:
        raise UserError("Enter how many liters of beer go in one unit.")
    with tx() as t:
        if cid:
            old = T("composite_products").set_index("id_composite").loc[cid, "name"]
            t.update("composite_products", cid, d)
            t.delete_where("composite_product_items", "composite_id", cid)
            t.rename(old, d["name"], "composite_inventory.composite_name")
        else:
            cid = t.insert("composite_products", {"status": "Active", **d})
        rows = [{"component_type": "Beer", "component_name": d["recipe_name"], "quantity": liters, "unit": "L"}] + comps
        t.insert_many("composite_product_items", [{"composite_id": cid, **r} for r in rows])
    return cid


def create_order(cust, dep, day, delivery, currency, notes, lines):
    if not cust or not dep:
        raise UserError("Choose a customer and a warehouse.")
    if not lines:
        raise UserError("Add at least one product with a quantity.")
    if delivery < day:
        raise UserError("The delivery date is before the order date.")
    total = sum(x["qty"] * x["price"] for x in lines)
    with tx() as t:
        oid = t.insert("sales_orders", {"order_date": day, "delivery_date": delivery, "customer_id": cust["id_customer"], "customer_name": cust["name"], "deposit_id": dep["id_deposit"], "deposit_name": dep["name"],
                                        "status": "Draft", "currency": currency, "subtotal": total, "total": total, "notes": notes, "created_by": t.user})
        no = f"SO-{day:%Y%m%d}-{int(oid):04d}"
        t.update("sales_orders", oid, {"order_no": no})
        t.insert_many("sales_order_items", [{"sales_order_id": oid, "product_id": x["id"], "product_name": x["name"], "quantity": x["qty"], "unit": x["unit"], "unit_price": x["price"], "line_total": x["qty"] * x["price"]} for x in lines])
    st.session_state["order_sel"] = oid
    return no


def order_lines(oid):
    """Itens do pedido, com o id do produto resolvido pelo nome quando faltar."""
    it = T("sales_order_items")
    it = it[it["sales_order_id"] == sid(oid)]
    by = dict(zip(T("composite_products")["name"], T("composite_products")["id_composite"]))
    return it.assign(product_id=[p or by.get(n, "") for p, n in zip(it["product_id"], it["product_name"])])


def set_order(o, action):
    """Confirma, entrega ou cancela. A entrega baixa o estoque uma vez só; cancelar uma entregue devolve."""
    oid = o["id_sales_order"]
    with tx() as t:
        cur = txt(t.get("sales_orders", oid).get("status"))
        if action == "confirm":
            if cur != "Draft":
                raise UserError(f"This order is already {cur.lower()}.")
            t.update("sales_orders", oid, {"status": "Confirmed", "confirmed_date": today()})
            return
        lines = order_lines(oid)
        if lines["product_id"].eq("").any():
            raise UserError("These products no longer exist in Products: " + ", ".join(lines.loc[lines["product_id"] == "", "product_name"]))
        need_ = lines.groupby(["product_id", "product_name"])["quantity"].sum()
        base = {"warehouse": o["deposit_name"], "movement_date": today(), "currency": o["currency"], "sales_order_id": oid, "notes": f"Order {o['order_no'] or oid}"}
        if action == "fulfill":
            if cur not in {"Draft", "Confirmed"}:
                raise UserError(f"This order is already {cur.lower()}.")
            short = [f"{n}: need {fmt(q)}, have {fmt(fg_stock(t, p, o['deposit_name']))}" for (p, n), q in need_.items() if fg_stock(t, p, o["deposit_name"]) + 1e-9 < q]
            if short:
                raise UserError(f"Not enough stock in {o['deposit_name']}. " + "; ".join(short) + ".")
            t.insert_many("composite_inventory", [{**base, "composite_id": p, "composite_name": n, "quantity_units": -u, "batch_id": bt, "reason": "Order Fulfillment"} for (p, n), q in need_.items() for bt, u in take(fg_batches(p, o["deposit_name"]), q)])
            t.update("sales_orders", oid, {"status": "Fulfilled", "fulfilled_date": today()})
        elif action == "cancel":
            if cur == "Cancelled":
                raise UserError("This order is already cancelled.")
            if cur == "Fulfilled":
                inv = T("composite_inventory")
                out = inv[(inv["sales_order_id"] == oid) & (inv["reason"] == "Order Fulfillment")]
                back = [(r["composite_id"], r["composite_name"], -r["quantity_units"], r["batch_id"]) for r in out.to_dict("records")] or [(p, n, q, "") for (p, n), q in need_.items()]
                t.insert_many("composite_inventory", [{**base, "composite_id": p, "composite_name": n, "quantity_units": q, "batch_id": bt, "reason": "Order Cancelled"} for p, n, q, bt in back])
            t.update("sales_orders", oid, {"status": "Cancelled", "fulfilled_date": None})


# ---------- Backup ----------
def export_xlsx():
    """Todas as tabelas em um Excel. O mesmo arquivo serve para restaurar."""
    buf = io.BytesIO()
    bad = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for t, df in db().load(*DATA_TABLES).items():
            out = df[[c for c in df.columns if c in db().cols[t] or c == PK[t]]].copy()
            for c in out.columns:
                if out[c].dtype == object or str(out[c].dtype) in {"str", "string"}:
                    out[c] = [bad.sub("", str(v)) if txt(v) else None for v in out[c]]
            out.to_excel(w, sheet_name=t[:31], index=False)
            for row in w.sheets[t[:31]].iter_rows(min_row=2):
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"  # texto que começa com "=" não vira fórmula
    return buf.getvalue()


def store_backup(content, name, note):
    with tx() as t:
        return t.insert("admin_backups", {"filename": name, "uploaded_at": now(), "uploaded_by": t.user, "note": note, "content": content})


def restore_xlsx(content, name):
    """Substitui as tabelas presentes no arquivo. Salva antes uma cópia do estado atual."""
    try:
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, dtype=object)
    except Exception as e:
        raise UserError("This file is not a readable Excel workbook.") from e
    known = {t[:31]: t for t in DATA_TABLES}
    use = {known[s]: df for s, df in sheets.items() if s in known}
    if not use:
        raise UserError("No sheet in this file matches a table of the app. Use a file created by Export.")
    d = db()
    store_backup(export_xlsx(), f"before_restore_{now():%Y%m%d_%H%M}.xlsx", f"Automatic copy made before restoring {name}")
    done = {}
    with tx() as t:
        for tb, df in use.items():
            t.touched.add(tb)
            pk = d.pk[tb]
            if pk not in df and PK[tb] in df:
                df = df.rename(columns={PK[tb]: pk})
            cols = [c for c in df.columns if c in d.cols[tb]]
            rows = [{c: d.value(tb, c, v) for c, v in zip(cols, r)} for r in df[cols].itertuples(index=False, name=None)]
            t.c.execute(text(f"DELETE FROM {tb}"))
            if rows:
                t.c.execute(text(f"INSERT INTO {tb} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"), rows)
            if d.pg and t.c.execute(text("SELECT pg_get_serial_sequence(:t, :c)"), {"t": tb, "c": pk}).scalar():
                t.c.execute(text(f"SELECT setval(pg_get_serial_sequence('{tb}', '{pk}'), COALESCE((SELECT MAX({pk}) FROM {tb}), 0) + 1, false)"))
            done[tb] = len(rows)
    return done


# ---------- PDF ----------
def _pdf(title, right, build, confidential=False):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ink, grey, line = colors.HexColor("#16242B"), colors.HexColor("#5B6B73"), colors.HexColor("#D5DCE0")
    P = {"n": ParagraphStyle("n", fontName="Helvetica", fontSize=9, leading=12, textColor=ink), "b": ParagraphStyle("b", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=ink),
         "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=ink, spaceBefore=12, spaceAfter=5), "g": ParagraphStyle("g", fontName="Helvetica", fontSize=8, leading=11, textColor=grey),
         "t": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=20, leading=25, textColor=ink), "r": ParagraphStyle("r", fontName="Helvetica", fontSize=9, leading=12, alignment=2, textColor=ink)}

    def safe(v):
        # Helvetica só cobre o alfabeto ocidental
        return html.escape(str(v)).replace("→", "to").encode("cp1252", "replace").decode("cp1252").replace("\n", "<br/>")

    def p(v, s="n"):
        return Paragraph(safe(v), P[s])

    W = A4[0] - 36 * mm

    def table(head, rows, widths, nums=(), total=None):
        body = [[p(h, "b") if i not in nums else Paragraph(f"<b>{safe(h)}</b>", P["r"]) for i, h in enumerate(head)]]
        body += [[p(c, "r" if i in nums else "n") for i, c in enumerate(r)] for r in rows]
        if total:
            body.append([Paragraph(f"<b>{safe(c)}</b>", P["r" if i in nums else "n"]) for i, c in enumerate(total)])
        tb = Table(body, colWidths=[W * x / sum(widths) for x in widths], repeatRows=1)
        tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ink), ("LINEBELOW", (0, 1), (-1, -1), 0.3, line), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
        return tb

    logo = logo_path()

    def page(c, doc):
        c.saveState()
        x, y = 18 * mm, A4[1] - 14 * mm
        if logo:
            try:
                im = Image(logo)
                w = 9 * mm * im.imageWidth / im.imageHeight
                c.drawImage(logo, x, y - 3.5 * mm, width=w, height=9 * mm, mask="auto")
                x += w + 4 * mm
            except Exception:
                pass
        c.setFillColor(ink)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(x, y, title.encode("cp1252", "replace").decode("cp1252"))
        c.setFont("Helvetica", 8)
        c.setFillColor(grey)
        c.drawRightString(A4[0] - 18 * mm, y, right)
        c.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
        if confidential:
            c.setFont("Helvetica", 7)
            c.drawString(18 * mm, 11 * mm, "Schouskjelleren Brewing & Production Software, made by Joao Alberto Kolling")
            c.drawString(18 * mm, 8 * mm, "CONFIDENTIAL: proprietary production data. Internal use only. Do not distribute without authorization.")
        c.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=24 * mm, bottomMargin=18 * mm, title=title)
    doc.build(build(p, table, Spacer, Image, W, mm), onFirstPage=page, onLaterPages=page)
    return buf.getvalue()


def order_pdf(o):
    lines = order_lines(o["id_sales_order"])
    c = T("customers").set_index("id_customer")
    c = c.loc[o["customer_id"]].to_dict() if o["customer_id"] in c.index else {}
    cur = o["currency"] or CUR

    def build(p, table, Spacer, Image, W, mm):
        out = [p(o["order_no"] or f"Order #{o['id_sales_order']}", "t"), p(f"Status: {o['status']}. Ordered {day(o['order_date'])}, delivery {day(o['delivery_date'])}.", "g"), p("Customer", "h"), p(o["customer_name"] or c.get("name", ""), "b")]
        for k, lab in (("org_no", "Org. no. "), ("delivery_address", ""), ("email", ""), ("phone", "")):
            if c.get(k):
                out.append(p(lab + c[k]))
        out += [p("Dispatched from", "h"), p(o["deposit_name"]), p("Items", "h"),
                table(["Product", "Qty", "Unit", f"Unit price ({cur})", f"Total ({cur})"], [[r["product_name"], fmt(r["quantity"]), r["unit"], fmt(r["unit_price"], 2), fmt(r["line_total"], 2)] for r in lines.to_dict("records")],
                      [6, 1.2, 1.2, 2, 2], nums=(1, 3, 4), total=["Total", "", "", "", fmt(num(o["total"], lines["line_total"].sum()), 2)])]
        if o["notes"]:
            out += [p("Notes", "h"), p(o["notes"])]
        return out
    return _pdf("Order confirmation", f"Generated {now():%Y-%m-%d %H:%M}", build)


def batch_pdf(bid):
    b = batches().set_index("id_batch", drop=False).loc[bid].to_dict()
    rec = T("recipes").set_index("id_recipe")
    rec = rec.loc[b["recipe_id"]].to_dict() if b["recipe_id"] in rec.index else {}
    names = dict(zip(T("breweries")["id_brewery"], T("breweries")["name"]))
    ev, rd, cons, keg = batch_events(bid), readings(bid), T("production_consumptions"), T("production_keg_runs")
    cons, keg = cons[cons["batch_id"] == bid], keg[keg["batch_id"] == bid]

    def build(p, table, Spacer, Image, W, mm):
        fg = rd["gravity"].dropna()
        facts = [("Brewery", names.get(b["brewery_id"], b["brewery_id"])), ("System", b["brewhouse"]), ("Planned", day(b["planned_date"])), ("Finished", day(b["finished_date"])), ("Status", f"{b['stage_name']} / {b['status']}"), ("Vessel", b["current_vessel"]),
                 ("Brewed", f"{fmt(b['brewed_volume_l'])} L" if num(b["brewed_volume_l"]) else ""), ("Efficiency", f"{fmt(b['efficiency'], 1)} %" if num(b["efficiency"]) else ""), ("OG", f"{fmt(b['og'], 1)} °P" if num(b["og"]) else ""),
                 ("Last gravity", f"{fmt(fg.iloc[-1], 1)} °P, {fmt(abv(b['og'], fg.iloc[-1]), 1)} % ABV" if len(fg) else ""), ("IBU / EBC", f"{fmt(rec.get('ibus'))} / {fmt(rec.get('ebc'))}" if rec else ""), ("Losses", f"{fmt(b['loss_l'])} L")]
        facts = [(k, txt(v) or "-") for k, v in facts]
        out = [p(b["recipe_name"], "t"), p(f"Batch #{bid}, code {b['batch_code'] or bid}", "g"), Spacer(1, 4 * mm), table(["", "", "", ""], [[facts[i][0], facts[i][1], facts[i + 1][0], facts[i + 1][1]] for i in range(0, len(facts), 2)], [2, 4, 2, 4])]
        if b["notes"]:
            out += [p("Notes", "h"), p(b["notes"])]
        acts = ev[ev["event_type"].str.lower() != "reading"]
        out.append(p("Events", "h"))
        out.append(table(["Date", "Event", "From / to", "Notes"], [[day(r["event_date"]), r["event_type"], " → ".join(x for x in dict.fromkeys([r["from_vessel"], r["to_vessel"]]) if x), r["notes"]] for r in acts.to_dict("records")], [2, 2.4, 3, 5]) if len(acts) else p("No events logged.", "g"))
        if len(rd):
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.figure import Figure
            f = Figure(figsize=(7.2, 2.6))
            show = [(c, n) for c, n in (("gravity", "Gravity (°P)"), ("temp", "Temp (°C)"), ("pressure", "Pressure (bar)")) if rd[c].notna().sum() > 1]
            for i, (c, n) in enumerate(show):
                ax = f.add_subplot(1, len(show), i + 1)
                s = rd[rd[c].notna()]
                ax.plot((s["event_date"] - rd["event_date"].min()).dt.total_seconds() / 86400, s[c], color="#0086a8", lw=1.8, marker="o", ms=3)
                ax.set_title(n, fontsize=8, loc="left")
                ax.set_xlabel("Days", fontsize=7)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25)
                ax.spines[["top", "right"]].set_visible(False)
            img = io.BytesIO()
            if show:
                f.tight_layout()
                f.savefig(img, format="png", dpi=170)
                img.seek(0)
            out += [p("Fermentation", "h"), *([Image(img, width=W, height=W * 2.6 / 7.2)] if show else []),
                    table(["Date", "Gravity °P", "Temp °C", "Bar", "pH", "Notes"], [[f"{r['event_date']:%Y-%m-%d %H:%M}", fmt(r["gravity"], 2), fmt(r["temp"], 1), fmt(r["pressure"], 2), fmt(r["ph"], 2), r["notes"]] for r in rd.to_dict("records")], [3, 1.6, 1.4, 1.2, 1.2, 4], nums=(1, 2, 3, 4))]
        out.append(p("Materials", "h"))
        out.append(table(["Ingredient", "Qty", "Unit", f"Cost ({CUR})"], [[r["ingredient_name"], fmt(r["quantity"], 2), r["unit"], fmt(r["total_cost"], 2)] for r in cons.to_dict("records")], [6, 2, 1.5, 2], nums=(1, 3), total=["Total", "", "", fmt(cons["total_cost"].sum(), 2)]) if len(cons) else p("No materials logged.", "g"))
        out.append(p("Kegging", "h"))
        out.append(table(["Product", "Units", "Beer (L)", "Warehouse", f"Cost ({CUR})"], [[r["composite_name"], fmt(r["units_produced"]), fmt(r["beer_volume_l"]), r["warehouse"], fmt(r["actual_cost"], 2)] for r in keg.to_dict("records")], [5, 1.2, 1.5, 2.5, 2], nums=(1, 2, 4)) if len(keg) else p("No kegging logged.", "g"))
        f = fills()
        f = f[f["batch_id"] == bid]
        old = [(v, x) for v, x in serving().items() if x["id_batch"] == bid and not x["fill"]]
        rows = [[r["vessel"], day(r["filled_date"]), fmt(r["filled_l"]), day(r["emptied_date"]) or f"In service, {fmt(r['remaining_l'])} L left"] for r in f.to_dict("records")] + [[v, day(x["since"]), fmt(x["filled"]), "In service"] for v, x in old]
        out.append(p("Serving tanks", "h"))
        out.append(table(["Tank", "Filled on", "Beer (L)", "Emptied on"], rows, [4, 2.5, 1.8, 4], nums=(2,)) if rows else p("No beer sent to serving tanks.", "g"))
        br, kl, sv, loss, left, gap = mass_balance(b)
        out.append(p("Volume balance", "h"))
        out.append(table(["", "Liters", "Share of brewed"], [[n, fmt(v), f"{v / br * 100:.1f} %" if br else ""] for n, v in (("Brewed", br), ("Packaged", kl), ("Serving tanks", sv), ("Recorded loss", loss), ("Still in production tank", left), ("Not accounted for", gap))], [5, 2, 3], nums=(1, 2)))
        return out
    return _pdf(f"Production report, batch #{bid}", f"Generated {now():%Y-%m-%d %H:%M}", build, confidential=True)


# =====================================================================
# 3. INTERFACE
# =====================================================================
INK, MUTED, LINE = "#16242B", "#5B6B73", "#D5DCE0"
SERIES = ["#0086a8", "#e8702a", "#6a4ce2", "#e0a100", "#d4588c"]
EVENT_COLORS = {"Production": "#17494D", "Brewing": "#17494D", "Transfer": "#1F5FA8", "Packaging": "#A34A10", "Cleaning": "#51606A", "Maintenance": "#A3273A", "Meeting": "#5A3FC0", "Task": "#7A5A00", "Other": "#51606A"}
EVENT_TYPES = ["Brewing", "Fermentation", "Transfer", "Packaging", "Cleaning", "Maintenance", "Meeting", "Other"]
THEME = {"primaryColor": "#17494D", "backgroundColor": "#FFFFFF", "secondaryBackgroundColor": "#EFF3F4", "textColor": INK, "borderColor": LINE, "baseRadius": "0.3rem", "showWidgetBorder": True,
         "font": "Barlow:https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&display=swap", "headingFont": "Barlow", "linkColor": "#0A6C8A", "chartCategoricalColors": SERIES}

MODES = {"light": {k: THEME[k] for k in ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor", "borderColor", "linkColor")},
         "dark": {"primaryColor": "#35929A", "backgroundColor": "#10191D", "secondaryBackgroundColor": "#1A262C", "textColor": "#E6EDF0", "borderColor": "#33434B", "linkColor": "#6CC3D5"}}
CSS = """<style>
.stApp{--ink:light-dark(#16242B,#E6EDF0);--muted:light-dark(#5B6B73,#9FB0B8);--line:light-dark(#D5DCE0,#33434B);--grid:light-dark(#E8EDEF,#26343B);--red:light-dark(#A3273A,#F08A98);--orange:light-dark(#A34A10,#F0A060);--pale:light-dark(#F6F8F9,#17232A);--soft:light-dark(#EFF3F4,#22313A);--edge:light-dark(#B9C5CA,#4A5C65);--warnbg:light-dark(#FBF1F2,#33202A);--past:light-dark(#CFDCDD,#2C4A50);--on:light-dark(#17494D,#2A8289)}
.js-plotly-plot :is(.xtick,.ytick,.legend,.annotation,.g-xtitle,.g-ytitle) text,.js-plotly-plot text.bartext-outside{fill:var(--ink)!important}.js-plotly-plot :is(.xtick,.ytick) text{fill:var(--muted)!important}
.js-plotly-plot .gridlayer path{stroke:var(--grid)!important}.js-plotly-plot :is(.xlines-above,.ylines-above,.zl){stroke:var(--line)!important}
[data-testid="stSidebar"] [data-testid="stImage"] img{background:light-dark(transparent,#fff);border-radius:.3rem}
[data-testid="stMainBlockContainer"]{padding-top:3.2rem;padding-bottom:4rem;max-width:1380px}
h1{font-size:2rem!important;font-weight:600!important;letter-spacing:-.01em;padding-bottom:.55rem!important}
h2{font-size:1.35rem!important;font-weight:600!important}h3{font-size:1.08rem!important;font-weight:600!important}
[data-testid="stMetricValue"]{font-size:1.7rem;font-weight:600;font-variant-numeric:tabular-nums}
[data-testid="stMetricLabel"] p{color:var(--muted)}
.lede{color:var(--muted);margin:-.75rem 0 .6rem;max-width:70ch}
.hd{color:var(--muted);font-size:.82rem;font-weight:500;margin-bottom:-.6rem}
.cellar{display:grid;grid-template-columns:repeat(auto-fill,minmax(196px,1fr));gap:1.4rem 1.2rem;margin:.4rem 0 1rem}
.tank{display:flex;gap:.8rem;align-items:flex-end;min-width:0}
.tank .tk{position:relative;width:64px;height:100px;flex:none}.tank .tk>*{position:absolute;inset:0;width:100%;height:100%}
.tk .bd{background:var(--soft)}.tk .ln{background:var(--ink)}
.tk.co .bd{mask:url("@CB@") 0 0/100% 100%;-webkit-mask:url("@CB@") 0 0/100% 100%}.tk.co .ln{mask:url("@CL@") 0 0/100% 100%;-webkit-mask:url("@CL@") 0 0/100% 100%}
.tk.ro .bd{mask:url("@RB@") 0 0/100% 100%;-webkit-mask:url("@RB@") 0 0/100% 100%}.tk.ro .ln{mask:url("@RL@") 0 0/100% 100%;-webkit-mask:url("@RL@") 0 0/100% 100%}
.tank .tx{min-width:0;line-height:1.3;font-size:.86rem;padding-bottom:.15rem;color:var(--ink)}
.tank .nm{font-weight:600;font-size:1.02rem}
.tank .be{font-weight:500;overflow-wrap:anywhere}
.tank .mu{color:var(--muted);font-variant-numeric:tabular-nums}
.tank .wa{color:var(--orange);font-weight:600}
.att{padding:.45rem .8rem;border-left:3px solid var(--edge);background:var(--pale);border-radius:.2rem;color:var(--ink);font-size:.95rem}.att.ur{border-left-color:var(--red);background:var(--warnbg)}
.agenda{display:grid;grid-template-columns:6.2rem 1fr;gap:.35rem .8rem;font-size:.93rem;color:var(--ink)}
.agenda .d{color:var(--muted);font-variant-numeric:tabular-nums}.agenda .late{color:var(--red);font-weight:600}
.cal{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));border-top:1px solid var(--line);border-left:1px solid var(--line);color:var(--ink)}
.cal>div{border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:.3rem .35rem;min-width:0}
.cal .dow{font-size:.82rem;font-weight:600;color:var(--muted)}
.cal .day{min-height:6.4rem}.cal .off{background:var(--pale)}
.cal .n{font-size:.85rem;font-variant-numeric:tabular-nums;display:inline-block;min-width:1.5rem;text-align:center;margin-bottom:.2rem}
.cal .now .n{background:var(--on);color:#fff;border-radius:1rem;font-weight:600}
.ev{color:#fff;font-size:.78rem;line-height:1.25;padding:.15rem .35rem;border-radius:.2rem;margin-bottom:.2rem;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow-wrap:anywhere}
.ev.done{opacity:.55;text-decoration:line-through}
.key{display:flex;flex-wrap:wrap;gap:.3rem 1rem;font-size:.84rem;color:var(--muted);margin-top:.5rem}.key i{display:inline-block;width:.7rem;height:.7rem;border-radius:.15rem;margin-right:.35rem;vertical-align:-.05rem}
.steps{display:flex;flex-wrap:wrap;gap:.25rem;margin:.2rem 0 .9rem;font-size:.86rem}
.steps span{padding:.22rem .7rem;background:var(--soft);color:var(--muted);border-radius:.2rem}.steps .past{background:var(--past);color:var(--ink)}.steps .on{background:var(--on);color:#fff;font-weight:600}
@media(max-width:640px){[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])>[data-testid="stColumn"]{min-width:44%!important;flex:1 1 44%!important}.cal .ev{font-size:0;height:.5rem;padding:0}.cal .day{min-height:3.4rem}.cellar{grid-template-columns:1fr 1fr;gap:1rem .6rem}.tank{gap:.5rem}.tank .tk{width:46px;height:72px}}
</style>"""


# O tema escuro é o do próprio Streamlit. Ele guarda a escolha por endereço, então o botão grava para todas as páginas.
THEME_JS = """<span hidden>.</span><script>/*@N@*/(async()=>{
const app=document.querySelector('.stApp');if(!app)return;
const to=getComputedStyle(app).colorScheme.includes('dark')?'Light':'Dark',slugs=@SLUGS@;
let dir=location.pathname;const last=dir.split('/').pop();if(slugs.includes(last))dir=dir.slice(0,-last.length);if(!dir.endsWith('/'))dir+='/';
const save=()=>{for(const p of ['',...slugs])localStorage.setItem('stActiveTheme-'+dir+p+'-v2',JSON.stringify(to))};
const hide=document.createElement('style');hide.textContent='[data-testid="stMainMenuPopover"]{opacity:0!important}';document.head.append(hide);
const wait=async q=>{for(let i=40;i>0;i--){const e=document.querySelector(q);if(e)return e;await new Promise(r=>setTimeout(r,25))}};
const menu=document.querySelector('[data-testid="stMainMenuButton"]');
if(menu)menu.click();
const item=menu&&await wait('[data-testid="stMainMenuItem-theme-'+to+'"]');
if(item){item.click();save();await new Promise(r=>setTimeout(r,60));if(document.querySelector('[data-testid="stMainMenuPopover"]'))menu.click();setTimeout(()=>hide.remove(),400)}
else{save();location.reload()}
})()</script>"""


def theme_button():
    if st.button("Light or dark mode", key="theme_btn", icon=":material/contrast:"):
        st.html(THEME_JS.replace("@N@", uuid.uuid4().hex).replace("@SLUGS@", json.dumps([p.url_path for p in PAGES.values() if p.url_path])), unsafe_allow_javascript=True)


def apply_theme():
    """Tema embutido, para o app ficar certo mesmo sem .streamlit/config.toml."""
    try:
        from streamlit import config
        want = {f"theme.{k}": v for k, v in THEME.items()} if config.get_option("theme.primaryColor") is None else {}
        want |= {f"theme.{m}.{k}": v for m, t in MODES.items() for k, v in t.items()}
        if config.get_option("client.toolbarMode") == "minimal":
            want["client.toolbarMode"] = "viewer"  # "minimal" esconde a escolha de tema do menu
        want = {k: v for k, v in want.items() if config.get_option(k) != v}
        for k, v in want.items():
            config.set_option(k, v)
    except Exception:
        log.exception("theme not applied")
        want = {}
    if want and not st.session_state.get("_themed"):  # só na primeira visita depois de o servidor ligar
        st.session_state["_themed"] = True
        st.rerun()
    st.html(CSS)


def fmt(v, d=None):
    """1234.5 -> '1 234.5'. Sem casas definidas, mostra só as necessárias."""
    if v is None or (isinstance(v, float) and v != v) or v == "":
        return ""
    v = num(v)
    if d is None:
        d = 0 if abs(v - round(v)) < 5e-4 or abs(v) >= 1000 else (1 if abs(v) >= 100 else 2)
        s = f"{v:,.{d}f}"
        s = s.rstrip("0").rstrip(".") if "." in s else s
    else:
        s = f"{v:,.{d}f}"
    s = s.replace(",", "\u00a0")
    return s[1:] if s.strip("-0.") == "" and s.startswith("-") else s


def money(v, d=0, cur=None):
    return f"{fmt(v, d)} {cur or CUR}"


def day(v):
    d = pd.to_datetime(v, errors="coerce")
    return "" if pd.isna(d) else f"{d:%Y-%m-%d}"


def lookup(ids, values, default=0.0):
    """Casa ids com números de outra tabela, mesmo que alguma esteja vazia."""
    d = values.to_dict()
    return pd.Series([num(d.get(i), default) for i in ids], index=ids.index, dtype=float)


def as_date(v, default=None):
    d = pd.to_datetime(v, errors="coerce")
    return default if pd.isna(d) else d.date()


def plural(n, one, many=None):
    return f"{fmt(n)} {one if abs(num(n) - 1) < 1e-9 else many or one + 's'}"


def esc(v):
    return html.escape(txt(v))


@st.cache_data(show_spinner=False)
def logo_path():
    here = Path(__file__).resolve().parent
    for base in (here, Path.cwd()):
        for p in ("assets/logo", "logo"):
            for e in ("png", "jpg", "jpeg", "webp"):
                f = base / f"{p}.{e}"
                if f.is_file():
                    return str(f)
    return None


def title(text_, lede=""):
    st.title(text_, anchor=False)
    if lede:
        st.html(f"<p class='lede'>{esc(lede)}</p>")


def h(text_):
    st.subheader(text_, anchor=False)


def sections(key, names):
    """Subpáginas. Só a seção aberta é calculada (st.tabs calcularia todas)."""
    return st.segmented_control("Section", names, default=names[0], required=True, key=key, label_visibility="collapsed")


def pick(label, options, key, fmt_=str, **kw):
    """Selectbox que não quebra quando a opção guardada deixou de existir."""
    options = list(options)
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    return st.selectbox(label, options, key=key, format_func=fmt_, **kw)


def locked(what="make changes"):
    """Avisa quando está em modo leitura. Devolve True se não pode editar."""
    if can_write():
        return False
    st.info(("Turn off read-only mode in the sidebar" if is_admin() else "Sign in as admin in the sidebar") + f" to {what}.", icon=":material/lock:")
    return True


def confirm(label, message, key, yes=None, **kw):
    """Botão com confirmação. Devolve True quando confirmado."""
    with st.popover(label, **kw):
        st.write(message)
        return st.button(yes or label, key=key, type="primary")


def table(df, spec, key=None, height=None, empty="Nothing here yet."):
    """Tabela com rótulos e formatos. spec: {coluna: (rótulo, tipo)}."""
    if df is None or df.empty:
        st.caption(empty)
        return
    C = st.column_config
    cfg = {}
    for c, (lab, k) in spec.items():
        if k == "date":
            cfg[c] = C.DateColumn(lab, format="YYYY-MM-DD")
        elif k == "time":
            cfg[c] = C.DatetimeColumn(lab, format="YYYY-MM-DD HH:mm")
        elif k.startswith("n"):
            cfg[c] = C.NumberColumn(lab, format=f"%.{k[1:] or 0}f")
        elif k == "bool":
            cfg[c] = C.CheckboxColumn(lab)
        else:
            cfg[c] = C.TextColumn(lab)
    out = df[list(spec)]
    size = {"height": height} if height else ({"height": 420} if len(out) > 11 else {})
    st.dataframe(out, column_config=cfg, hide_index=True, width="stretch", key=key, placeholder="", **size)


def csv_button(df, name, key, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key=key, icon=":material/download:")


def step_for(unit):
    return (0.1, "%.3f") if txt(unit).lower() in {"kg", "l", "lb"} else (1.0, "%.2f")


def lines(key, opts, label, unit=None, init=None, price=None, hint=None, what="Ingredient", add="Add line", empty_rows=1, price_label="Unit price"):
    """Editor de itens: uma linha por item, com quantidade e, opcionalmente, preço.

    opts: ids disponíveis. label(id), unit(id), price(id) descrevem cada um; hint(id, qtd) devolve (texto, é_problema).
    init: [{"item": id, "qty": n, "price": n, "unit": u}]. Devolve só as linhas preenchidas.
    """
    ss, k = st.session_state, f"ln_{key}"
    if k not in ss:
        ss[k] = [{"rid": uuid.uuid4().hex[:8], "item": None, "qty": 0.0, **r} for r in (init or [{}] * empty_rows)]
    rows = ss[k]
    W = [4.2, 1.7, 1.7, 2.4, 0.6] if price else [4.2, 1.7, 3, 0.6]
    if rows:
        for c, n in zip(st.columns(W), [what, "Quantity", *([price_label] if price else []), ""]):
            if n:
                c.html(f"<div class='hd'>{n}</div>")

    def drop(rid):
        ss[k] = [r for r in ss[k] if r["rid"] != rid]

    out = []
    for r in rows:
        rid = r["rid"]
        c = st.columns(W, vertical_alignment="center")
        ok = list(opts) + ([r["item"]] if r["item"] and r["item"] not in opts else [])
        wk = f"{k}_{rid}_i"
        if wk not in ss or (ss[wk] is not None and ss[wk] not in ok):
            ss[wk] = r["item"] if r["item"] in ok else None
        item = c[0].selectbox(what, ok, key=wk, format_func=label, placeholder="Choose", label_visibility="collapsed")
        u = txt((unit(item) if unit else "") or r.get("unit")) if item else ""
        step, f = step_for(u)
        qk = f"{k}_{rid}_q"
        ss.setdefault(qk, float(r["qty"]))
        qty = c[1].number_input(f"Quantity {u}", min_value=0.0, step=step, format=f, key=qk, label_visibility="collapsed")
        p = 0.0
        if price:
            pk = f"{k}_{rid}_p_{item}"
            ss.setdefault(pk, float(r["price"]) if r.get("price") is not None and item == r["item"] else float(price(item) if item else 0))
            p = c[2].number_input(price_label, min_value=0.0, step=0.5, format="%.2f", key=pk, label_visibility="collapsed")
            r["price"] = p
        c[-1].button("", icon=":material/close:", key=f"{k}_{rid}_x", on_click=drop, args=(rid,), type="tertiary", help="Remove line")
        r.update(item=item, qty=qty)
        if item:
            note, bad = hint(item, qty) if hint else ("", False)
            note = f"{u}. {note}" if u and note else u or note
            if note:
                c[-2].markdown(f":small[:red[{note}]]" if bad else f":small[:gray[{note}]]")
            if qty > 0:
                out.append({"item": item, "qty": qty, "price": p, "unit": u})
    st.button(add, icon=":material/add:", key=f"{k}_add", on_click=lambda: ss[k].append({"rid": uuid.uuid4().hex[:8], "item": None, "qty": 0.0}))
    return out


def clear_lines(key):
    for k in [k for k in st.session_state if str(k).startswith(f"ln_{key}")]:
        del st.session_state[k]


class Ing:
    """Ingredientes prontos para os editores: opções, rótulos, unidade e aviso de estoque."""

    def __init__(self, only=None):
        df = ingredients()
        self.by = {r["id_ingredient"]: r for r in df.to_dict("records")}
        self.names = {}
        for i, r in self.by.items():
            self.names.setdefault(norm(r["name"]), i)
        use = [i for i, r in self.by.items() if r["status"].lower() != "inactive" and (only is None or only(r))]
        self.opts = sorted(use, key=lambda i: self.label(i).lower())

    def label(self, i):
        r = self.by.get(i)
        if r is None:
            return f"{str(i)[1:]} (not in Ingredients)"
        return f"{r['name']}, {r['manufacturer']}" if r["manufacturer"] else r["name"]

    def unit(self, i):
        return self.by[i]["unit"] if i in self.by else ""

    def cost(self, i):
        return self.by[i]["cost"] if i in self.by else 0.0

    def key(self, name):
        """Nome gravado -> id; nomes sem cadastro viram '?nome' para não se perderem."""
        return self.names.get(norm(name)) or f"?{name}"

    def have(self, i, qty):
        r = self.by.get(i)
        if r is None:
            return "This name isn't registered in Ingredients. Choose a substitute.", True
        return f"{fmt(r['stock'])} {r['unit']} in stock." + (" Not enough." if qty > r["stock"] + 1e-9 else ""), qty > r["stock"] + 1e-9

    def rows(self, ls):
        bad = [self.label(x["item"]) for x in ls if x["item"] not in self.by]
        if bad:
            raise UserError("Choose a registered ingredient instead of: " + ", ".join(bad))
        return [{**x, "row": self.by[x["item"]]} for x in ls]


# ---------- Tanques ----------
EBC_SCALE = [(4, "#F8E9A0"), (6, "#F5D76E"), (8, "#F0C04A"), (12, "#E5A02C"), (16, "#D4851D"), (22, "#BC6A17"), (30, "#9A4E12"), (40, "#77380F"), (55, "#54260C"), (75, "#3A1A0A"), (9999, "#231007")]


def beer_color(ebc):
    e = num(ebc)
    return next(c for lim, c in EBC_SCALE if e <= lim) if e > 0 else "#E5A02C"


TANK_BODY = {"co": "M6 16Q32 4 58 16V64L40 92H24L6 64Z", "ro": "M6 16Q32 4 58 16V84Q32 96 6 84Z"}


def svg_uri(inner):
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 100' preserveAspectRatio='none'>{inner}</svg>"
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


for _k, _b in TANK_BODY.items():  # as cores vêm do tema, claro ou escuro
    CSS = CSS.replace(f"@{_k[0].upper()}B@", svg_uri(f"<path d='{_b}'/>")).replace(f"@{_k[0].upper()}L@", svg_uri(f"<path d='{_b}' fill='none' stroke='#000' stroke-width='1.8' stroke-linejoin='round'/><path d='M32 10V4' stroke='#000' stroke-width='2.4'/>"))


@st.cache_data(show_spinner=False, max_entries=500)
def tank_img(kind, pct, color):
    """Só a cerveja, recortada na forma do tanque."""
    top = 96 - 86 * max(0, min(1, pct))
    fill = f"<rect x='0' y='{top:.1f}' width='64' height='100' fill='{color}'/><rect x='0' y='{top:.1f}' width='64' height='2.5' fill='#fff' opacity='.55'/>" if pct > 0 else ""
    return svg_uri(f"<defs><clipPath id='c'><path d='{TANK_BODY[kind]}'/></clipPath></defs><g clip-path='url(#c)'>{fill}</g>")


def is_tank(type_):
    return bool(re.search(r"tank|bbt|ferment|serv", txt(type_), re.I)) and not re.search(r"liquor", txt(type_), re.I)


def tanks():
    eq = T("equipment")
    return eq[pd.Series([is_tank(x) for x in eq["type"]], index=eq.index, dtype=bool)]


def tank_places():
    """Tanques por local de produção: [(nome do local, tabela)]. Sem local válido, vão para o fim."""
    occ, eq, df = holding(), T("equipment"), tanks()
    extra = eq[eq["name"].isin(occ) & ~eq["name"].isin(df["name"])]  # cerveja em algo que não é do tipo tanque
    lost = [{"name": n, "type": "Not in Equipment", "capacity_liters": 0.0, "status": "", "brewery_id": b.get("brewery_id")} for n, b in occ.items() if n not in set(eq["name"])]
    df = pd.concat([x for x in (df, extra, pd.DataFrame(lost)) if len(x)]) if len(extra) or lost else df
    br = T("breweries")
    names = {i: n for i, n in zip(br["id_brewery"], br["name"]) if n}
    key = pd.Series([sid(x) if sid(x) in names else "" for x in df["brewery_id"]], index=df.index, dtype=object)
    return [(names.get(i, "No location set"), df[key == i]) for i in [*names, ""] if (key == i).any()]


def tank_board(buttons=None):
    """Os tanques de cada local. buttons(nomes) desenha os botões do local, se houver."""
    places = tank_places()
    if not places:
        st.info("No tanks yet. Add fermenters and bright tanks in Equipment to see the cellar here.")
    for name, df in places:
        if len(places) > 1 or name != "No location set":
            h(name)
        if len(places) > 1 and name == "No location set":
            st.caption("Choose the brewery of these tanks in Equipment.")
        draw_tanks(df)
        if buttons:
            buttons(set(df["name"]))


def draw_tanks(df):
    """Cada tanque desenhado com o volume real e a cor da cerveja (EBC da receita)."""
    occ = holding()
    ebc = dict(zip(T("recipes")["id_recipe"], T("recipes")["ebc"]))
    brew = T("production_events")
    brew = brew[brew["event_type"].str.lower() == "brew"].drop_duplicates("batch_id", keep="last").set_index("batch_id")["event_date"]
    cells = []
    for r in df.to_dict("records"):
        b, cap = occ.get(r["name"]), num(r["capacity_liters"])
        if b:
            vol = b["volume"]
            pct = vol / cap if cap > 0 else 0.6
            d0 = brew.get(b["id_batch"])
            days = f"day {(today() - d0.date()).days}" if d0 is not None and not pd.isna(d0) else ""
            info = (f"<div class='be'>{esc(b['recipe_name'])}</div><div class='mu'>{fmt(vol)}" + (f" of {fmt(cap)}" if cap > 0 else "") + f" L</div><div class='mu'>{esc(b['stage_name'])}{', since ' + format(b['since'], '%d %b') if 'since' in b else ', ' + days if days else ''}</div>")
            if b["also"]:
                info += f"<div class='wa'>Also assigned here: {esc('; '.join(b['also']))}</div>"
            if r["type"] == "Not in Equipment":
                info += "<div class='wa'>Not in Equipment</div>"
            color = beer_color(ebc.get(b["recipe_id"]))
        else:
            pct, color = 0, "#fff"
            state = r["status"] or "Empty"
            if state == "In Use":
                state = "Empty"
            info = f"<div class='{'wa' if state in ('Cleaning', 'Maintenance', 'Out of Service') else 'mu'}'>{'Needs cleaning' if state == 'Cleaning' else esc(state)}</div>" + (f"<div class='mu'>{fmt(cap)} L</div>" if cap > 0 else "")
        kind = "co" if "ferment" in r["type"].lower() or "unitank" in r["type"].lower() else "ro"
        img = tank_img(kind, round(pct, 3), color)
        cells.append(f"<div class='tank'><div class='tk {kind}'><span class='bd'></span><img src='{img}' alt='{esc(r['name'])}, {round(pct * 100)}% full'><span class='ln'></span></div><div class='tx'><div class='nm'>{esc(r['name'])}</div>{info}</div></div>")
    st.markdown(f"<div class='cellar'>{''.join(cells)}</div>", unsafe_allow_html=True)


# ---------- Gráficos ----------
def chart(fig, key, height=300):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=28, b=8), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Barlow, sans-serif", size=13, color=INK), legend=dict(orientation="h", y=1.12, x=0, title=None),
                      hoverlabel=dict(bgcolor="#fff", font_color=INK), bargap=0.35, barcornerradius=4, colorway=SERIES, separators=". ")
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont_color=MUTED, title_font_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor="#E8EDEF", zerolinecolor=LINE, tickfont_color=MUTED, title_font_color=MUTED, automargin=True)
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def hbar(names, values, key, unit="", d=0):
    """Ranking em barras horizontais, com o valor escrito na ponta."""
    names, values = list(names)[::-1], list(values)[::-1]
    short = [n if len(str(n)) <= 34 else str(n)[:32] + "…" for n in names]
    fig = go.Figure(go.Bar(x=values, y=list(range(len(names))), orientation="h", marker_color=SERIES[0], text=[fmt(v, d) for v in values], textposition="outside", cliponaxis=False, customdata=names,
                           hovertemplate="%{customdata}<br>%{text} " + unit + "<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(names))), ticktext=short, showgrid=False, zeroline=False)
    fig.update_xaxes(visible=False, range=[min(0, min(values, default=0)) * 1.15, max(values, default=1) * 1.18 or 1])
    chart(fig, key, max(140, 34 * len(names) + 40))


def month_bars(df, date_col, series, key, unit="", height=300):
    """Barras por mês. series: {coluna: nome}."""
    m = df.assign(_m=df[date_col].dt.to_period("M"))
    g = m.groupby("_m")[list(series)].sum()
    if g.empty:
        st.caption("No data in this period.")
        return
    g = g.reindex(pd.period_range(g.index.min(), g.index.max(), freq="M"), fill_value=0)
    fig = go.Figure([go.Bar(x=[p.strftime("%b %Y") for p in g.index], y=g[c], name=n, marker_color=SERIES[i], customdata=[fmt(v) for v in g[c]], hovertemplate=f"%{{x}}<br>{n}: %{{customdata}} {unit}<extra></extra>") for i, (c, n) in enumerate(series.items())])
    fig.update_layout(showlegend=len(series) > 1)
    fig.update_yaxes(title=unit)
    chart(fig, key, height)


def fermentation_chart(rd, key, usual=None, start=None):
    """Curvas em painéis separados, porque cada medida tem a sua escala."""
    show = [(c, n, col) for c, n, col in (("gravity", "Gravity, °P", SERIES[0]), ("temp", "Temperature, °C", SERIES[1]), ("pressure", "Pressure, bar", SERIES[2]), ("ph", "pH", SERIES[4])) if rd[c].notna().any()]
    if not show:
        return
    fig = make_subplots(rows=1, cols=len(show), subplot_titles=[n for _, n, _ in show], horizontal_spacing=0.07)
    for i, (c, n, col) in enumerate(show, 1):
        s = rd[rd[c].notna()]
        if c == "gravity" and usual and start is not None:
            fig.add_trace(go.Scatter(x=[start + pd.Timedelta(days=int(k)) for k in usual], y=list(usual.values()), mode="lines", line=dict(color="#8FA0A8", width=2, dash="dot"), name="Usual", hovertemplate="Usual on day %{customdata}<br>%{y:.1f}<extra></extra>", customdata=list(usual)), 1, i)
        fig.add_trace(go.Scatter(x=s["event_date"], y=s[c], mode="lines+markers", line=dict(color=col, width=2), marker_size=8, name=n, hovertemplate="%{x|%d %b %H:%M}<br>%{y}<extra></extra>"), 1, i)
        fig.update_yaxes(rangemode="tozero" if c in {"gravity", "pressure"} else "normal", row=1, col=i)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickformat="%d %b", nticks=5)
    fig.update_annotations(font_size=13, font_color=INK)
    chart(fig, key, 260)


# =====================================================================
# 4. PÁGINAS
# =====================================================================
def go_batch(bid):
    st.session_state["batch_sel"] = sid(bid)
    st.session_state["prod_sec"] = "Batches"
    st.switch_page(PAGES["production"])


# ---------- Dashboard ----------
def agenda_items(d0, d1):
    """Eventos do calendário, tarefas e entregas num período: [(data, tipo, título, detalhe, id)]."""
    out = []
    for e in T("calendar_events").to_dict("records"):
        a, b = as_date(e["start_date"]), as_date(e["end_date"])
        if a is None:
            continue
        b = min(b or a, a + timedelta(days=60))
        for i in range((max(b, a) - a).days + 1):
            x = a + timedelta(days=i)
            if d0 <= x <= d1:
                out.append((x, e["event_type"] or "Other", e["title"], " ".join(v for v in (e["equipment"], e["notes"]) if v), e["id_event"]))
    for e in T("tasks").to_dict("records"):
        x = as_date(e["due_date"])
        if x and d0 <= x <= d1:
            out.append((x, "Task", e["title"], e["description"], "done" if e["status"] == "Done" else ""))
    return sorted(out, key=lambda r: (r[0], r[1], r[2]))


def page_dashboard():
    need("production_batches", "production_events", "equipment", "recipes", "serving_tanks", "breweries")
    title("Cellar")
    b, sv = batches(), serving()
    live = b[b["active"] & (b["current_vessel"] != "")].to_dict("records")

    def buttons(names):
        mine = [r for r in live if tank_name(r["current_vessel"]) in names]
        if not mine and not names & set(sv):
            return
        with st.container(horizontal=True):
            for r in mine:
                if st.button(f"Open {r['current_vessel']}", key=f"dash_{r['id_batch']}", help=r["label"]):
                    go_batch(r["id_batch"])
            for v in sv:
                if v in names and st.button(f"Open {v}", key=f"dash_s_{v}", help=f"{sv[v]['label']}, in service"):
                    goto("production", {"prod_sec": "Serving", "sv_sel": v})
    tank_board(buttons)
    for r in misplaced():  # só aparece se uma cerveja brassada ficou sem tanque
        with st.container(horizontal=True, vertical_alignment="center"):
            st.warning(f"{r['label']} was brewed, but " + ("is not in any tank." if not r["current_vessel"] else "the brew was saved only halfway."), icon=":material/warning:", width="stretch")
            if st.button("Fix it", key=f"fix_{r['id_batch']}"):
                go_batch(r["id_batch"])


def today_sec():
    """Avisos, agenda da semana, estoque baixo e validades."""
    need("sales_orders", "tasks")
    ing, o = ingredients(), T("sales_orders")
    low = ing[ing["low"] & (ing["status"].str.lower() != "inactive")]
    open_ = o[o["status"].isin(["Draft", "Confirmed"])]
    left, right = st.columns([3, 2], gap="large")
    with left:
        attention_list()
        h("Next 7 days")
        t0 = today()
        items = [(d, "Task" if k == "Task" else k, n, x) for d, k, n, x, i in agenda_items(t0, t0 + timedelta(days=7)) if i != "done" and k != "Production"]
        items += [(as_date(r["delivery_date"], t0), "Delivery", f"{r['customer_name']}, {r['order_no']}", r["deposit_name"]) for r in open_.to_dict("records") if as_date(r["delivery_date"], t0) <= t0 + timedelta(days=7)]
        items += [(x["start"], "Brew", f"Brew {x['name']}" + (f" into {x['vessel']}" if x["vessel"] else ""), "") for x in schedule() if x["planned"] and x["start"] <= t0 + timedelta(days=7)]
        o_ = open_orders()
        items += [(as_date(r["expected_date"]), "Arrival", f"Arrival from {r['supplier']}", "") for r in o_.drop_duplicates("id_purchase_order").to_dict("records") if as_date(r["expected_date"]) and as_date(r["expected_date"]) <= t0 + timedelta(days=7)]
        clean = tanks()
        items += [(as_date(r["cleaning_due"]), "Cleaning", f"Clean {r['name']}", "") for r in clean.to_dict("records") if as_date(r["cleaning_due"]) and as_date(r["cleaning_due"]) <= t0 + timedelta(days=7)]
        eq = T("equipment")
        items += [(as_date(r["next_maintenance"]), "Maintenance", f"Service {r['name']}", "") for r in eq.to_dict("records") if as_date(r["next_maintenance"]) and as_date(r["next_maintenance"]) <= t0 + timedelta(days=7)]
        if items:
            html_ = ""
            for d, k, n, x in sorted(items, key=lambda r: (r[0], r[2]))[:14]:
                when = "Today" if d == t0 else ("Tomorrow" if d == t0 + timedelta(days=1) else f"{d:%a %d %b}")
                late = d < t0
                html_ += f"<div class='{'late' if late else 'd'}'>{f'{(t0 - d).days} d late' if late else when}</div><div>{esc(n)}</div>"
            st.html(f"<div class='agenda'>{html_}</div>")
            if len(items) > 14:
                st.caption(f"And {len(items) - 14} more in Calendar.")
        else:
            st.caption("Nothing scheduled.")
    with right:
        h("Running low")
        if low.empty:
            st.caption("Every ingredient is above its minimum.")
        else:
            table(low.sort_values("value")[["name", "stock", "low_stock_threshold", "unit"]], {"name": ("Ingredient", "t"), "stock": ("Stock", "n1"), "low_stock_threshold": ("Minimum", "n1"), "unit": ("Unit", "t")})
        soon = ing[(ing["expiry_date"].notna()) & (ing["stock"] > 0) & (ing["expiry_date"] <= pd.Timestamp(today() + timedelta(days=30)))].sort_values("expiry_date")
        if len(soon):
            h("Expiring in 30 days")
            table(soon, {"name": ("Ingredient", "t"), "stock": ("Stock", "n1"), "unit": ("Unit", "t"), "expiry_date": ("Expires", "date")})


# ---------- Produção ----------
STAGES = ["Planned", "Fermenting", "Conditioning", "Kegging", "Ready to Finish", "Completed"]


def page_production():
    need("production_batches", "production_events", "production_consumptions", "production_keg_runs", "recipes", "recipe_items", "ingredients", "equipment", "breweries", "composite_products", "composite_product_items", "deposits", "composite_inventory", "purchase_orders", "purchase_order_items", "purchases", "calendar_events", "serving_tanks")
    title("Production")
    sec = sections("prod_sec", ["Batches", "New batch", "Serving", "Finished"])
    if sec == "Batches":
        production_batches()
    elif sec == "New batch":
        new_batch()
    elif sec == "Serving":
        serving_sec()
    else:
        finished_batches()


def production_batches():
    b = batches()
    live = b[b["active"]].assign(_t=lambda x: x["current_vessel"] == "").sort_values(["_t", "planned_date"], ascending=[True, False])
    if live.empty:
        st.info("No active batches. Plan one in New batch.", icon=":material/info:")
        return
    by = {r["id_batch"]: r for r in live.to_dict("records")}
    bid = pick("Batch", by, "batch_sel", lambda i: f"{by[i]['label']}, {by[i]['stage_name'].lower()}" + (f" in {by[i]['current_vessel']}" if by[i]["current_vessel"] else f" for {day(by[i]['planned_date'])}"))
    r = by[bid]
    if bid in {x["id_batch"] for x in misplaced()}:
        place_form(r)
    batch_header(r)
    sec = sections("batch_sec", ["Overview", "Add action", "Readings", "Manage"]) if can_write() else "Overview"
    if sec == "Overview":
        batch_overview(r)
    elif sec == "Add action":
        batch_action(r)
    elif sec == "Readings":
        batch_readings(r)
    else:
        batch_manage(r)


@st.fragment
def place_form(r):
    """Aparece quando o brew foi registrado e a cerveja não está em tanque nenhum."""
    bid, g = r["id_batch"], place_guess(r)
    with st.container(border=True):
        h("This beer was brewed, but it isn't in a tank")
        st.write("Say where it is and how much there is. This doesn't change the ingredient stock.")
        if can_write():
            free = {n: n for n in ([g["vessel"]] if g["vessel"] and g["vessel"] not in occupied() else [])}
            free.update(vessel_options(r, 0))
            if r["current_vessel"]:
                free = {tank_name(r["current_vessel"]): r["current_vessel"], **free}
            c = st.columns([2, 1, 1], vertical_alignment="bottom")
            v = pick_in(c[0], "Tank", free, f"pl_v_{bid}", free.get)
            left = c[1].number_input("Beer in the tank now, L", min_value=0.0, value=float(g["left"]), step=10.0, key=f"pl_l_{bid}")
            if g["vessel"] and g["vessel"] in occupied() and not r["current_vessel"]:
                st.caption(f"It was brewed into {g['vessel']}, which now holds {occupied()[g['vessel']]['label']}.")
            if c[2].button("Put in tank", type="primary", key=f"pl_go_{bid}"):
                act(lambda: place_in_tank(r, v, left, g), f"{r['recipe_name']} is in {v}.")
            st.caption("If this beer is already gone, put it in a tank and then use Add action, Finish Batch.")
        else:
            locked("fix it")
        if g["missing"]:
            st.warning("The brew has no stock record for: " + ", ".join(g["missing"]) + ". If they were used, take them out in Ingredients, Adjust stock.")


def batch_header(r):
    i = STAGES.index(r["stage_name"]) if r["stage_name"] in STAGES else 0
    st.html("<div class='steps'>" + "".join(f"<span class='{'on' if j == i else 'past' if j < i else ''}'>{s}</span>" for j, s in enumerate(STAGES)) + "</div>")
    rd = readings(r["id_batch"])
    g = rd["gravity"].dropna()
    if num(r["brewed_volume_l"]) <= 0:
        rec = T("recipes").set_index("id_recipe")
        og = num(rec.loc[r["recipe_id"], "og"]) if r["recipe_id"] in rec.index else 0
        c = st.columns(4)
        c[0].metric("Planned", f"{fmt(r['volume'])} L", help=f"About {fmt(r['volume'] // 20)} KeyKegs of 20 L")
        c[1].metric("Brew date", day(r["planned_date"]) or "Not set")
        c[2].metric("Target OG", f"{fmt(og, 1)} °P" if og else "Not set")
        c[3].metric("Brewhouse", r["brewhouse"] or "Not set")
        return
    c = st.columns(5)
    c[0].metric("In the tank" if r["active"] else "Left over", f"{fmt(r['volume'])} L", help=f"About {fmt(r['volume'] // 20)} KeyKegs of 20 L")
    c[1].metric("Vessel", r["current_vessel"] or ("None yet" if r["active"] else "None"))
    c[2].metric("OG", f"{fmt(r['og'], 1)} °P" if num(r["og"]) else "Not set")
    c[3].metric("Last gravity", f"{fmt(g.iloc[-1], 1)} °P" if len(g) else "No reading", help=f"Read on {day(rd.loc[g.index[-1], 'event_date'])}" if len(g) else None)
    c[4].metric("ABV now", f"{fmt(abv(r['og'], g.iloc[-1]), 1)} %" if len(g) and num(r["og"]) else "Unknown", help="Balling formula, from OG and the last gravity reading")


def batch_overview(r, pdf_open=True):
    bid = r["id_batch"]
    rd, ev = readings(bid), batch_events(bid)
    if len(rd):
        h("Fermentation")
        usual = typical_gravity(r["recipe_id"], bid)
        fermentation_chart(rd, f"ferm_{bid}", usual, brew_dates().get(bid))
        if usual:
            st.caption("Dotted line: the median gravity of earlier batches of this beer, day by day.")
    a, b = st.columns(2, gap="large")
    with a:
        h("Timeline")
        tl = ev[ev["event_type"].str.lower() != "reading"]
        mv = [" to ".join(x for x in dict.fromkeys([p, q]) if x) for p, q in zip(tl["from_vessel"], tl["to_vessel"])]
        table(tl.assign(mv=mv), {"event_date": ("Date", "date"), "event_type": ("Action", "t"), "mv": ("Vessel", "t"), "notes": ("Notes", "t"), "created_by": ("By", "t")}, empty="No actions recorded yet.")
        kg = T("production_keg_runs")
        kg = kg[kg["batch_id"] == bid]
        if len(kg):
            h("Kegging")
            table(kg, {"composite_name": ("Product", "t"), "units_produced": ("Units", "n0"), "beer_volume_l": ("Beer, L", "n0"), "warehouse": ("Warehouse", "t"), "actual_cost": (f"Cost, {CUR}", "n0")})
        f = fills()
        f = f[f["batch_id"] == bid]
        if len(f):
            h("Serving tanks")
            table(f, {"vessel": ("Tank", "t"), "filled_date": ("Filled on", "date"), "filled_l": ("Filled, L", "n0"), "remaining_l": ("Left, L", "n0"), "emptied_date": ("Emptied on", "date")})
    with b:
        h("Materials")
        cs = T("production_consumptions")
        cs = cs[cs["batch_id"] == bid]
        table(cs, {"ingredient_name": ("Ingredient", "t"), "quantity": ("Qty", "n1"), "unit": ("Unit", "t"), "lot_number": ("Lot", "t"), "total_cost": (f"Cost, {CUR}", "n0")}, empty="Materials appear here after the brew is recorded.")
        beer, pack = batch_cost(bid)
        if beer:
            v = num(r["brewed_volume_l"])
            st.caption(f"Beer {money(beer)}" + (f", {money(beer / v, 2)} per liter" if v else "") + (f". Packaging {money(pack)}" if pack else "") + ".")
        if r["notes"]:
            h("Notes")
            st.text(r["notes"])
        if pdf_open:
            pdf_button(bid)


def pdf_button(bid):
    k = f"pdf_{bid}"
    if st.button("Prepare production report", key=f"mk_{k}", icon=":material/picture_as_pdf:"):
        with st.spinner("Building the PDF"):
            st.session_state[k] = batch_pdf(bid)
    if k in st.session_state:
        st.download_button("Download PDF", st.session_state[k], f"production_report_batch_{bid}.pdf", "application/pdf", key=f"dl_{k}", type="primary")


def vessel_options(r, vol, kinds=r"."):
    """Tanques livres onde o volume cabe. {nome: rótulo}."""
    occ, out = blocked(), {}
    for e in tanks().to_dict("records"):
        if e["name"] in occ or not re.search(kinds, e["type"], re.I) or not capacity_ok(e["capacity_liters"], vol) or e["status"] in {"Maintenance", "Out of Service"}:
            continue
        out[e["name"]] = f"{e['name']}, {fmt(e['capacity_liters'])} L" + (" (needs cleaning)" if e["status"] == "Cleaning" else "")
    return out


ACTIONS = ["Brew", "Reading", "Dry Hop", "Add Adjunct", "Conditioning", "Transfer", "Kegging", "Serving", "Finish Batch"]


def batch_action(r):
    brewed = num(r["brewed_volume_l"]) > 0 or (batch_events(r["id_batch"])["event_type"].str.lower() == "brew").any()
    kinds = [a for a in ACTIONS if (a == "Brew") != brewed]
    if not brewed:
        kinds = ["Brew"]
    kind = st.pills("Action", kinds, default=kinds[0], key=f"act_{r['id_batch']}_{brewed}", required=True)
    {"Brew": form_brew, "Reading": form_reading, "Dry Hop": form_addition, "Add Adjunct": form_addition, "Conditioning": form_conditioning, "Transfer": form_transfer, "Kegging": form_kegging, "Serving": form_serving, "Finish Batch": form_finish}[kind](r, kind)


@st.fragment
def form_brew(r, kind):
    bid = r["id_batch"]
    rec = T("recipes").set_index("id_recipe")
    rec = rec.loc[r["recipe_id"]].to_dict() if r["recipe_id"] in rec.index else {}
    c = st.columns(4)
    d = c[0].date_input("Brew date", today(), key=f"bd_{bid}")
    vol = c[1].number_input("Volume, L", min_value=0.0, value=num(r["planned_volume_l"]), step=10.0, key=f"bv_{bid}", help="Changing the volume recalculates the quantities below")
    og = c[2].number_input("OG, °P", min_value=0.0, max_value=45.0, value=num(rec.get("og")), step=0.1, key=f"bo_{bid}")
    eff = c[3].number_input("Efficiency, %", min_value=0.0, max_value=100.0, value=min(num(rec.get("efficiency")), 100.0), step=0.5, key=f"be_{bid}")
    free = vessel_options(r, vol, "ferment|unitank") or vessel_options(r, vol)
    c = st.columns([1, 3])
    if free:
        pv = tank_name(r["planned_vessel"])
        v = pick_in(c[0], "Fermenter", free, f"bf_{bid}", free.get, index=list(free).index(pv) if pv in free else 0)
        if pv and pv not in free:
            st.caption(f"The plan was {pv}, which is not free now.")
    else:
        v = None
        c[0].warning("No free tank fits this volume.")
    notes = c[1].text_input("Notes", key=f"bn_{bid}")
    base = num(rec.get("batch_volume"))
    scale = vol / base if base > 0 and vol > 0 else 1.0
    ing = Ing()
    h("Ingredients")
    if not base:
        st.caption("This recipe has no batch volume, so quantities are not scaled.")
    elif abs(scale - 1) > 1e-6:
        st.caption(f"Scaled from the {fmt(base)} L recipe to {fmt(vol)} L.")
    init = []
    for x in recipe_items(r["recipe_id"]).to_dict("records"):
        i = x["ing"]
        u = ing.unit(i) or x["unit"]
        q = convert(num(x["quantity"]) * scale, x["unit"], u)
        init.append({"item": i, "qty": round(q if q is not None else num(x["quantity"]) * scale, 3), "unit": u})
    key = f"brew_{bid}_{vol:g}"
    ls = lines(key, ing.opts, ing.label, ing.unit, init or None, hint=ing.have)
    short = [x for x in ls if x["item"] in ing.by and x["qty"] > ing.by[x["item"]]["stock"] + 1e-9]
    cost = sum(x["qty"] * ing.cost(x["item"]) for x in ls)
    st.caption(f"Materials {money(cost)}" + (f", {money(cost / vol, 2)} per liter" if vol else "") + ".")
    allow = st.checkbox("The stock numbers are wrong. Record anyway and let them go negative.", key=f"bneg_{bid}") if short else False
    if st.button("Record brew", type="primary", key=f"bgo_{bid}", disabled=not free):
        act(lambda: record_brew(r, d, vol, og, eff, v, notes, ing.rows(ls), allow), lambda cost: f"Brew recorded. Materials cost {money(cost)}.", lambda _: clear_lines(f"brew_{bid}"))


def pick_in(col, *a, **kw):
    with col:
        return pick(*a, **kw)


def form_reading(r, kind):
    bid = r["id_batch"]
    n = len(readings(bid))
    with st.form(f"rd_{bid}_{n}"):
        c = st.columns(6)
        d = c[0].date_input("Date", today())
        tm = c[1].time_input("Time", now().time().replace(second=0))
        g = c[2].number_input("Gravity, °P", value=None, step=0.1, format="%.2f")
        t_ = c[3].number_input("Temperature, °C", value=None, step=0.5)
        p = c[4].number_input("Pressure, bar", value=None, step=0.1)
        ph = c[5].number_input("pH", value=None, step=0.05, min_value=0.0, max_value=14.0)
        notes = st.text_input("Notes")
        go_ = st.form_submit_button("Save reading", type="primary")
    if go_:
        def save():
            if all(x is None for x in (g, t_, p, ph)) and not notes.strip():
                raise UserError("Enter at least one measurement.")
            when = datetime.combine(d, tm)
            if (readings(bid)["event_date"] == pd.Timestamp(when)).any():
                raise UserError("There is already a reading at this exact time.")
            with tx() as t:
                log_event(t, r, "Reading", when, {"gravity_plato": g, "temp_c": t_, "pressure_bar": p, "ph": ph}, notes=notes, undo=False)
        act(save, "Reading saved.")
    fermentation_chart(readings(bid), f"fr_{bid}")


@st.fragment
def form_addition(r, kind):
    bid = r["id_batch"]
    hop = kind == "Dry Hop"
    ing = Ing((lambda x: "hop" in x["category"].lower()) if hop else None)
    if hop and not ing.opts:
        ing = Ing()
    c = st.columns([1, 3])
    d = c[0].date_input("Date", today(), key=f"ad_{bid}_{kind}")
    notes = c[1].text_input("Notes", key=f"an_{bid}_{kind}_{len(batch_events(bid))}")

    def hint(i, q):
        note, bad = ing.have(i, q)
        if hop and convert(1, ing.unit(i), "g") and r["volume"]:
            note += f" {fmt(convert(q, ing.unit(i), 'g') / r['volume'], 1)} g/L."
        return note, bad
    key = f"add_{bid}_{kind}"
    ls = lines(key, ing.opts, ing.label, ing.unit, hint=hint)
    if st.button(f"Record {kind.lower()}", type="primary", key=f"ago_{bid}_{kind}"):
        act(lambda: record_addition(r, kind, d, notes, ing.rows(ls)), lambda c: f"{kind} recorded. Cost {money(c)}.", lambda _: clear_lines(key))


def form_conditioning(r, kind):
    with st.form(f"cond_{r['id_batch']}_{len(batch_events(r['id_batch']))}"):
        c = st.columns([1, 1, 2])
        d = c[0].date_input("Date", today())
        temp = c[1].number_input("Target temperature, °C", value=2.0, step=0.5)
        notes = c[2].text_input("Notes")
        go_ = st.form_submit_button("Record conditioning", type="primary")
    if go_:
        def save():
            with tx() as t:
                b = fresh_batch(t, r)
                log_event(t, b, "Conditioning", d, {"target_temp_c": temp}, notes=notes)
                t.update("production_batches", b["id_batch"], {"stage": "Conditioning"})
        act(save, "Conditioning recorded.")


def form_transfer(r, kind):
    free = vessel_options(r, r["volume"])
    if not free:
        st.warning(f"No free tank fits {fmt(r['volume'])} L.")
        return
    with st.form(f"tr_{r['id_batch']}_{len(batch_events(r['id_batch']))}"):
        c = st.columns([1, 1.4, 1, 2])
        d = c[0].date_input("Date", today())
        to = c[1].selectbox(f"From {r['current_vessel'] or 'current tank'} to", list(free), format_func=free.get, index=None, placeholder="Choose a tank")
        loss = c[2].number_input("Loss, L", min_value=0.0, step=1.0)
        notes = c[3].text_input("Notes")
        go_ = st.form_submit_button("Record transfer", type="primary")
    if go_:
        act(lambda: record_transfer(r, d, to, loss, notes), f"Moved to {to}. {r['current_vessel']} now needs cleaning." if r["current_vessel"] else f"Moved to {to}.")


@st.fragment
def form_kegging(r, kind):
    bid = r["id_batch"]
    if r["volume"] <= 0:
        st.info("There is no beer left in this batch to keg.")
        return
    p = T("composite_products")
    p = p[((p["recipe_id"] == r["recipe_id"]) & (p["recipe_id"] != "")) | (p["recipe_name"] == r["recipe_name"])]
    p = p[p["status"].str.lower() != "inactive"]
    if p.empty:
        st.info(f"No product uses {r['recipe_name']} yet. Create one in Products, for example a 20 L KeyKeg.")
        return
    by = {x["id_composite"]: x for x in p.to_dict("records")}
    c = st.columns([2, 1, 1.4, 1])
    cid = pick_in(c[0], "Product", by, f"kp_{bid}", lambda i: by[i]["name"])
    per = product_bom(cid)[0]
    fit = int((r["volume"] + 1e-6) // per) if per else 0
    units = c[1].number_input("Units", min_value=1, value=max(fit, 1), step=1, key=f"ku_{bid}_{cid}_{r['volume']:g}", help=f"{fmt(r['volume'])} L fill {fit} units")
    wh = pick_in(c[2], "Warehouse", warehouses(), f"kw_{bid}")
    d = c[3].date_input("Date", today(), key=f"kd_{bid}")
    notes = st.text_input("Notes", key=f"kn_{bid}_{r['volume']:g}")
    plan = kegging_plan(r, cid, units)
    over = plan["liters"] > r["volume"] + 1e-6
    st.write(f"Uses **{fmt(plan['liters'])} L** of {fmt(r['volume'])} L. Cost **{money(plan['unit_cost'], 2)}** per {by[cid]['output_unit'] or 'unit'}, beer and packaging.")
    if over:
        st.warning("That is more beer than the tank holds.")
    if plan["lines"]:
        table(pd.DataFrame([{"n": x["row"]["name"], "q": to_stock(x["qty"], x["unit"], x["row"]["unit"], x["row"]["name"]), "h": x["row"]["stock"], "u": x["row"]["unit"]} for x in plan["lines"]]), {"n": ("Packaging", "t"), "q": ("Needs", "n1"), "h": ("In stock", "n1"), "u": ("Unit", "t")})
    if plan["unknown"]:
        st.warning("Not registered in Ingredients, so stock and cost won't include: " + ", ".join(plan["unknown"]))
    if st.button("Record kegging", type="primary", key=f"kgo_{bid}", disabled=over):
        act(lambda: record_kegging(r, d, by[cid], float(units), wh, notes), lambda _: f"{plural(units, 'unit')} added to {wh}.")


@st.fragment
def form_serving(r, kind):
    """Enche tanques de serviço. O lote termina aqui, e o tanque continua ocupado."""
    bid, rem, cur = r["id_batch"], r["volume"], tank_name(r["current_vessel"])
    if rem <= 0:
        st.info("There is no beer left in this batch.")
        return
    cap = {e["name"]: tank_liters(e["capacity_liters"]) for e in tanks().to_dict("records")}
    free = [v for v in vessel_options(r, 0)]
    opts = sorted(dict.fromkeys([*([cur] if cur else []), *free]), key=lambda v: (not is_serving(v), v != cur))
    if not any(is_serving(v) for v in opts):
        st.warning("No serving tank is free. Mark one as empty in Serving, or add one in Equipment with the type Serving Tank.")
    start = [cur] if cur and is_serving(cur) else [v for v in opts if is_serving(v)][:1]
    c = st.columns([1, 3])
    d = c[0].date_input("Date", today(), key=f"sd_{bid}")
    to = c[1].multiselect("Serving tanks", opts, default=start, format_func=lambda v: f"{v}, {fmt(cap.get(v))} L" + (" (it's already here)" if v == cur else ""), key=f"st_{bid}", help="Choose more than one to split the batch")
    into, left = {}, rem
    if to:
        for col, v in zip(st.columns(max(len(to), 4)), to):
            fit = left if v == cur or not cap.get(v) else min(left, cap[v])
            into[v] = col.number_input(f"Into {v}, L", min_value=0.0, value=float(max(fit, 0)), step=10.0, key=f"sq_{bid}_{v}_{len(to)}_{rem:g}")
            left = max(left - into[v], 0)
            if v != cur and cap.get(v) and into[v] > cap[v] + 1e-6:
                col.caption(f":red[{v} holds {fmt(cap[v])} L.]")
    c = st.columns([1, 3])
    loss = c[0].number_input("Loss, L", min_value=0.0, step=1.0, key=f"sl_{bid}_{rem:g}", help="Beer lost in the transfer")
    notes = c[1].text_input("Notes", key=f"sn_{bid}_{rem:g}")
    out = sum(into.values()) + loss
    rest = rem - out
    finish = rest <= 1e-6
    if rest < -1e-6:
        st.error(f"That is {fmt(-rest)} L more than the batch has ({fmt(rem)} L).")
    elif finish:
        st.write("This empties the batch, so it is **finished** and the production report is ready. The serving tank stays in use until you mark it as empty.")
    else:
        finish = st.radio(f"{fmt(rest)} L are left over.", [False, True], format_func=lambda x: "Count them as loss and finish the batch" if x else f"They stay in {cur or 'the tank'}, for example to keg", key=f"sr_{bid}")
    over = any(v != cur and cap.get(v) and q > cap[v] + 1e-6 for v, q in into.items())
    if st.button("Send to serving and finish the batch" if finish else "Send to serving", type="primary", key=f"sgo_{bid}", disabled=over or rest < -1e-6 or not to):
        act(lambda: record_serving(r, d, into, loss, finish, notes), lambda done: f"{r['recipe_name']} is in {', '.join(to)}." + (" Batch finished, the report is below." if done else ""), lambda done: st.session_state.update(_goto_fin=bid) if done else None)


@st.fragment
def assign_form():
    """Lote encerrado, talvez na versão antiga, cuja cerveja está num tanque de serviço."""
    b = batches()
    b = b[b["status"].str.lower() == "completed"].assign(_s=lambda x: x["finished_date"].fillna(x["planned_date"])).sort_values("_s", ascending=False)
    if b.empty:
        st.caption("No finished batch yet.")
        return
    by = {r["id_batch"]: r for r in b.to_dict("records")}
    i = pick("Finished batch", by, "as_b", lambda k: f"{by[k]['label']}" + (f", finished {day(by[k]['finished_date'])}" if day(by[k]["finished_date"]) else ""))
    r = by[i]
    cap = {e["name"]: tank_liters(e["capacity_liters"]) for e in tanks().to_dict("records")}
    opts = sorted(vessel_options(r, 0), key=lambda v: not is_serving(v))
    if not opts:
        st.warning("No tank is free. Mark one as empty above, or add it in Equipment with the type Serving Tank.")
        return
    k = f"{i}_{len(fills())}"
    c = st.columns(4)
    v = pick_in(c[0], "Tank", opts, f"as_v_{k}", lambda x: f"{x}, {fmt(cap.get(x))} L" if cap.get(x) else x, index=0 if is_serving(opts[0]) else None, placeholder="Choose")
    d = c[1].date_input("Filled on", as_date(r["finished_date"], today()), key=f"as_d_{k}")
    br, kl, sv_, _, _, _ = mass_balance(r)
    room = max(br - kl - sv_, 0) if br else cap.get(v) or 0
    fill = c[2].number_input("Went into the tank, L", min_value=0.0, value=float(min(room, cap.get(v) or room)), step=10.0, key=f"as_f_{k}_{v}")
    left = c[3].number_input("Left now, L", min_value=0.0, value=float(fill), step=10.0, key=f"as_l_{k}_{v}_{fill:g}")
    notes = st.text_input("Notes", key=f"as_n_{k}")
    back, over = assign_check(r, fill)
    if over > 1e-6:
        st.warning(f"That is {fmt(over)} L more than this batch has left after packaging and other serving tanks.")
    elif back > 1e-6:
        st.info(f"{fmt(back)} L of this were recorded as loss when the batch was finished. They move from loss to serving, so the report is right.")
    big = cap.get(v) and fill > cap[v] + 1e-6
    if big:
        st.warning(f"{v} holds {fmt(cap[v])} L.")
    if st.button("Put in this tank", type="primary", key=f"as_go_{k}", disabled=bool(over > 1e-6 or big)):
        act(lambda: assign_finished(r, d, v, fill, left, notes), f"{r['recipe_name']} is in {v}.", lambda _: st.session_state.update(_goto_sv=v))


def serving_sec():
    """O que está nos tanques de serviço, independente do lote já ter terminado."""
    sv = serving()
    if sv:
        serving_now(sv)
    else:
        st.info("No beer in service. For a beer still in production, open it in Batches and use Add action, Serving. For a finished one, use the form below.")
    if can_write():
        h("Put a finished batch in a serving tank")
        st.caption("For beer that was already finished, also in the old version, and is in a serving tank.")
        assign_form()


def serving_now(sv):
    rows = []
    for v, x in sv.items():
        e = runs_out(x)
        rows.append({"v": v, "b": x["label"], "d": pd.Timestamp(x["since"]), "f": x["filled"], "r": x["volume"], "m": x["levels"][-1][0] if x["levels"] else "", "e": f"About {e:%d %b}" if e else ""})
    table(pd.DataFrame(rows), {"v": ("Tank", "t"), "b": ("Batch", "t"), "d": ("Filled on", "date"), "f": ("Filled, L", "n0"), "r": ("Left, L", "n0"), "m": ("Last measured", "t"), "e": ("Runs out", "t")})
    v = pick("Tank", sv, "sv_sel", lambda k: f"{k}, {sv[k]['recipe_name']}")
    x = sv[v]
    k = f"{v}_{x['fill']}_{x['volume']:g}_{len(x['levels'])}"
    a, b = st.columns(2, gap="large")
    with a:
        if not locked("update the tank"):
            h("How much is left?")
            c = st.columns([1, 1, 1], vertical_alignment="bottom")
            d = c[0].date_input("Date", today(), key=f"sv_d_{k}")
            left = c[1].number_input("Left in the tank, L", min_value=0.0, max_value=float(max(x["filled"], x["volume"])), value=float(x["volume"]), step=10.0, key=f"sv_l_{k}")
            if c[2].button("Save level", key=f"sv_s_{k}"):
                act(lambda: set_level(x, v, left, d), f"{v}: {fmt(left)} L left.")
            st.caption("Optional. With one measurement the app estimates when the tank runs out.")
            h("Is it empty?")
            with st.popover("Mark as empty", icon=":material/check:"):
                st.write(f"{v} leaves service and goes to the cleaning list.")
                dump = st.number_input("Beer thrown away, L", min_value=0.0, step=1.0, key=f"sv_w_{k}", help="Leave at 0 if it was all served")
                if st.button("The tank is empty", type="primary", key=f"sv_x_{k}"):
                    act(lambda: empty_serving(x, v, dump, d), f"{v} is free. It needs cleaning.")
    with b:
        h("Production report")
        st.write(f"**{x['label']}**" + (" is still active, so the report isn't final yet." if x["active"] else f", finished on {day(x['finished_date'])}." if day(x.get("finished_date")) else "."))
        pdf_button(x["id_batch"])
        if not x["active"] and st.button("Open the batch", key=f"sv_o_{v}"):
            st.session_state["_goto_fin"] = x["id_batch"]
            st.rerun()


@st.fragment
def form_finish(r, kind):
    bid, rem = r["id_batch"], r["volume"]
    st.write(f"**{fmt(rem)} L** left in {r['current_vessel'] or 'the tank'}." + (" If this beer goes to the bar, use **Serving** instead." if rem > 0 else ""))
    mode = st.radio("What happens to it?", list(FINISH), format_func=FINISH.get, key=f"fm_{bid}") if rem > 0 else "loss"
    c = st.columns([1, 1, 3])
    d = c[0].date_input("Date", today(), key=f"fd_{bid}")
    loss = rem
    if mode != "loss":
        loss = c[1].number_input("Loss, L", min_value=0.0, max_value=float(rem), step=1.0, key=f"fl_{bid}_{rem:g}")
    notes = c[2].text_input("Notes", key=f"fn_{bid}_{rem:g}")
    if st.button("Record loss" if mode == "keep" else "Finish batch", type="primary", key=f"fgo_{bid}"):
        act(lambda: record_finish(r, d, mode, loss, notes), "Loss recorded. The batch stays active." if mode == "keep" else f"Batch #{bid} finished.", lambda _: st.session_state.update(_goto_fin=bid) if mode == "loss" else None)


def batch_readings(r):
    rd = readings(r["id_batch"]).iloc[::-1]
    table(rd, {"event_date": ("When", "time"), "gravity": ("Gravity, °P", "n2"), "temp": ("Temperature, °C", "n1"), "pressure": ("Pressure, bar", "n2"), "ph": ("pH", "n2"), "notes": ("Notes", "t")}, empty="No readings yet. Add one in Add action.")
    if len(rd):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            by = {x["id_prod_event"]: f"{x['event_date']:%Y-%m-%d %H:%M}" + (f", {fmt(x['gravity'], 2)} °P" if x["gravity"] == x["gravity"] else "") for x in rd.to_dict("records")}
            e = pick("Reading to delete", by, f"rdel_{r['id_batch']}", by.get)
            if confirm("Delete reading", f"Delete the reading of {by[e]}?", f"rdx_{r['id_batch']}", "Delete", icon=":material/delete:"):
                def go_():
                    with tx() as t:
                        t.delete("production_events", e)
                act(go_, "Reading deleted.")


def batch_manage(r):
    bid = r["id_batch"]
    a, b = st.columns(2, gap="large")
    with a:
        brewed = num(r["brewed_volume_l"]) > 0
        with st.form(f"bm_{bid}"):
            h("Batch details")
            code = st.text_input("Batch code", r["batch_code"], max_chars=50)
            pd_ = st.date_input("Planned date", as_date(r["planned_date"], today()))
            if brewed:
                c = st.columns(3)
                bv = c[0].number_input("Brewed volume, L", min_value=0.0, value=num(r["brewed_volume_l"]), step=1.0)
                og = c[1].number_input("OG, °P", min_value=0.0, value=num(r["og"]), step=0.1)
                ef = c[2].number_input("Efficiency, %", min_value=0.0, max_value=100.0, value=min(num(r["efficiency"]), 100.0), step=0.5)
            else:
                pv = st.number_input("Planned volume, L", min_value=0.0, value=num(r["planned_volume_l"]), step=10.0)
            notes = st.text_area("Notes", r["notes"])
            go_ = st.form_submit_button("Save details", type="primary")
        if go_:
            def save():
                c_ = code.strip() or bid
                dup = T("production_batches")
                if ((dup["batch_code"] == c_) & (dup["id_batch"] != bid)).any():
                    raise UserError("Another batch already uses this code.")
                d = {"batch_code": c_, "planned_date": pd_, "notes": notes}
                with tx() as t:
                    b_ = fresh_batch(t, r)
                    if brewed:
                        # corrige o volume no tanque pela mesma diferença, sem apagar o que já foi envasado
                        d.update(brewed_volume_l=bv, og=og, efficiency=ef, volume_remaining_l=max(b_["volume"] + bv - num(b_["brewed_volume_l"]), 0))
                    else:
                        d.update(planned_volume_l=pv, volume_remaining_l=pv)
                        if as_date(r["planned_end"]) and as_date(r["planned_date"]):
                            d["planned_end"] = as_date(r["planned_end"]) + (pd_ - as_date(r["planned_date"]))
                    t.update("production_batches", bid, d)
                    move_production_event(t, bid, pd_)
            act(save, "Batch updated.")
    with b:
        h("Undo")
        u = undo_info(bid)
        if u is None:
            st.caption("Nothing to undo. Actions recorded in the old version can't be undone here, except a brew with nothing after it.")
        else:
            st.write(f"Last action: **{u['event_type']}** on {day(u['event_date'])}.")
            if confirm(f"Undo {u['event_type'].lower()}", "This returns the materials to stock and puts the batch back to how it was before.", f"undo_{bid}", "Undo it", icon=":material/undo:"):
                act(lambda: undo_last(r), lambda k: f"{k} undone.")
        ev = batch_events(bid)
        cs = T("production_consumptions")
        orphan = cs[(cs["batch_id"] == bid) & cs["meta"].str.contains(r'"event"\s*:\s*"Brew"', regex=True)]
        if len(orphan) and not (ev["event_type"].str.lower() == "brew").any():
            h("Recover stock")
            st.write(f"{len(orphan)} material lines belong to a brew that was deleted in an older version.")
            if confirm("Return them to stock", "This adds the quantities back to stock and deletes the leftover lines.", f"orph_{bid}", "Return to stock"):
                def rec():
                    idx = ing_index()
                    with tx() as t:
                        move_stock(t, [(idx[norm(x["ingredient_name"])], convert(num(x["quantity"]), x["unit"], idx[norm(x["ingredient_name"])]["unit"]) or 0) for x in orphan.to_dict("records") if norm(x["ingredient_name"]) in idx],
                                   reason="Recovery (orphaned Brew)", source=f"Batch #{bid} (Recovery)", batch_id=bid)
                        for i in orphan["id_consumption"]:
                            t.delete("production_consumptions", i)
                act(rec, "Stock recovered.")
        h("Cancel batch")
        if len(ev):
            st.caption("A batch with recorded actions can't be cancelled. Undo the actions first.")
        else:
            why = st.text_input("Reason", max_chars=200, key=f"cxr_{bid}")
            if confirm("Cancel batch", f"Cancel batch #{bid}?", f"cx_{bid}", "Cancel it"):
                def cx():
                    if not why.strip():
                        raise UserError("Write the reason for cancelling.")
                    with tx() as t:
                        b_ = fresh_batch(t, r)
                        log_event(t, b_, "Cancel Order", now(), {"reason": why}, to="", notes=why, undo=False)
                        t.update("production_batches", bid, {"status": "Cancelled", "stage": "Cancelled", "current_vessel": "", "cancelled_reason": why, "cancelled_by": t.user, "cancelled_at": now()})
                        t.touched.add("calendar_events")
                        t.c.execute(text("DELETE FROM calendar_events WHERE batch_id = :b AND event_type = 'Production'"), {"b": bid})
                act(cx, "Batch cancelled.")


@st.fragment
def new_batch():
    if locked("plan a batch"):
        return
    rec = T("recipes")
    if rec.empty:
        st.info("Create a recipe first, in Recipes.")
        return
    by = {r["id_recipe"]: r for r in rec.sort_values("name").to_dict("records")}
    rid = pick("Beer", by, "nb_recipe", lambda i: f"{by[i]['name']}" + (f", {by[i]['style']}" if by[i]["style"] else ""))
    r, br = by[rid], T("breweries")
    bn = dict(zip(br["id_brewery"], br["name"]))
    eq = T("equipment")
    sysm = eq.loc[eq["type"].str.contains("brew|kettle|system|pilot", case=False, regex=True), "name"].tolist()
    k = f"nb_{rid}_{st.session_state.get('nb_n', 0)}"
    c = st.columns(4)
    vol = c[0].number_input("Planned volume, L", min_value=1.0, value=max(num(r["batch_volume"], 1000), 1.0), step=10.0, key=f"{k}_v")
    d = c[1].date_input("Planned brew date", today(), key=f"{k}_d")
    n = c[2].number_input("Days in the tank", min_value=1, value=tank_days(rid), step=1, key=f"{k}_n", help="From the recipe, or from how long earlier batches took")
    opts = {v: (f, cap) for f, v, cap in free_tanks(vol, d, n)}
    lab = lambda v: f"{v}, {fmt(opts[v][1])} L, {'free' if opts[v][0] == d else 'free from ' + format(opts[v][0], '%d %b')}" if v else "Decide later"  # noqa: E731
    v = c[3].selectbox("Tank", [*opts, ""], format_func=lab, key=f"{k}_t_{d}_{n}_{vol:g}", help="The tank that is free first comes first")
    if not opts:
        st.warning(f"No fermenter holds {fmt(vol)} L.")
    elif v and opts[v][0] > d:
        st.warning(f"{v} is taken on {d:%d %b}. It's free for {n} days from {opts[v][0]:%d %b}.")
    c = st.columns(4)
    loc = c[0].selectbox("Brewery", list(bn), format_func=bn.get, index=list(bn).index(r["brewery_id"]) if r["brewery_id"] in bn else (0 if bn else None), key=f"{k}_l")
    bh = c[1].selectbox("Brewhouse", sysm, index=0 if sysm else None, accept_new_options=True, placeholder="Choose or type a name", key=f"{k}_b")
    code = c[2].text_input("Batch code", placeholder="Leave empty to use the batch number", max_chars=50, key=f"{k}_c")
    notes = c[3].text_input("Notes", key=f"{k}_o")
    scale, idx, short = vol / num(r["batch_volume"]) if num(r["batch_volume"]) else 1, ing_ids(), []
    for x in recipe_items(rid).to_dict("records"):
        w = idx.get(x["ing"])
        q = convert(num(x["quantity"]) * scale, x["unit"], w["unit"]) if w else None
        if q is not None and q > w["stock"] + 1e-9:
            short.append(f"{fmt(q - w['stock'])} {w['unit']} {w['name']}")
    if short:
        st.warning("Not enough in stock today. Missing " + ", ".join(short) + ". Planning, Materials counts the other brews and tells you when to order.")
    if st.button("Plan batch", type="primary", key=f"{k}_go"):
        def save():
            code_ = code.strip()
            if code_ and (T("production_batches")["batch_code"] == code_).any():
                raise UserError("Another batch already uses this code.")
            with tx() as t:
                b = t.insert("production_batches", {"batch_code": code_, "recipe_id": rid, "recipe_name": r["name"], "brewery_id": loc, "planned_date": d, "planned_end": d + timedelta(days=int(n)), "planned_vessel": v, "planned_volume_l": vol, "volume_remaining_l": vol, "brewhouse": bh or "",
                                                    "status": "Planned", "stage": "Production Order", "current_vessel": "", "loss_l": 0, "notes": notes, "created_by": t.user})
                if not code_:
                    t.update("production_batches", b, {"batch_code": b})
                t.insert("calendar_events", {"title": f"Production: {r['name']}", "event_type": "Production", "start_date": d, "end_date": d, "equipment": v or bh or "", "batch_id": b, "notes": notes, "created_by": t.user})
            return b

        def after(b):
            st.session_state.update(_goto_batch=b, nb_n=st.session_state.get("nb_n", 0) + 1)
        act(save, lambda b: f"Batch #{b} planned.", after)
    cost, bad = recipe_cost(rid)
    if num(r["batch_volume"]):
        st.caption(f"The recipe makes {fmt(r['batch_volume'])} L and costs {money(cost)} in materials at today's prices.")
    if bad:
        st.warning("These recipe ingredients aren't registered in Ingredients: " + ", ".join(bad))


def finished_batches():
    b = batches()
    b = b[~b["active"]].assign(_s=lambda x: x["finished_date"].fillna(x["cancelled_at"]).fillna(x["planned_date"])).sort_values("_s", ascending=False)
    if b.empty:
        st.info("Finished and cancelled batches appear here.")
        return
    cost = T("production_consumptions").groupby("batch_id")["total_cost"].sum()
    b = b.assign(cost=lookup(b["id_batch"], cost))
    q = st.text_input("Search", placeholder="Beer or batch code", key="fin_q")
    if q:
        b = b[b["label"].str.contains(q, case=False, regex=False)]
    if b.empty:
        st.caption("No batch matches this search.")
    else:
        by = {r["id_batch"]: r for r in b.to_dict("records")}
        i = pick("Open batch", by, "fin_sel", lambda i: by[i]["label"] + (f", finished {day(by[i]['finished_date'])}" if day(by[i]["finished_date"]) else ""))
        r = by[i]
        with st.container(horizontal=True, vertical_alignment="center"):
            pdf_button(i)
            u = undo_info(i) if can_write() and r["status"].lower() == "completed" else None
            if u is not None and txt((u["m"].get("prev") or {}).get("status")).lower() in DONE:
                if confirm("Undo serving tank", f"This takes the beer out of {u['to_vessel']} in the app and puts the loss back to how it was. The batch stays finished.", f"reopen_{i}", "Undo it", icon=":material/undo:"):
                    act(lambda: undo_last(r), lambda k: f"{r['label']}: serving tank undone.")
            elif u is not None and confirm("Reopen batch", f"This undoes the last action, {u['event_type'].lower()} on {day(u['event_date'])}, and makes the batch active again.", f"reopen_{i}", "Reopen it", icon=":material/undo:"):
                act(lambda: undo_last(r), lambda k: f"{r['label']} is active again.", lambda _: st.session_state.update(_goto_batch=i))
            if can_write() and r["status"].lower() == "completed" and st.button("Put in a serving tank", key=f"as_open_{i}", icon=":material/sports_bar:", type="primary"):
                goto("production", {"_goto_as": i})
        if not can_write():
            st.info("To put this beer in a serving tank, " + ("turn off read-only mode" if is_admin() else "sign in as admin") + " in the sidebar.", icon=":material/lock:")
        elif r["status"].lower() != "completed":
            st.caption("This batch was cancelled, so it can't go to a serving tank.")
        with st.expander(f"All finished batches ({len(b)})"):
            table(b, {"label": ("Batch", "t"), "planned_date": ("Brewed", "date"), "finished_date": ("Finished", "date"), "brewed_volume_l": ("Brewed, L", "n0"), "loss_l": ("Loss, L", "n0"), "og": ("OG, °P", "n1"), "cost": (f"Materials, {CUR}", "n0"), "status": ("Status", "t"), "cancelled_reason": ("Reason", "t")})
        batch_header(r)
        here = [v for v, x in serving().items() if x["id_batch"] == i]
        if here:
            st.info(f"This beer is being served from {', '.join(here)}.", icon=":material/sports_bar:")
        batch_overview(r, False)


# ---------- Receitas ----------
STYLES = ["Pilsner", "Helles", "Märzen", "Kellerbier", "Zwickl", "Vienna Lager", "Dunkel", "Bock", "Weizen", "Dunkelweizen", "Pale Ale", "IPA", "DIPA", "Bitter", "ESB", "Porter", "Stout", "Imperial Stout", "Saison", "Belgian Ale", "Berliner Weisse", "Sour", "Other"]


def page_recipes():
    need("recipes", "recipe_items", "ingredients", "breweries", "composite_products", "production_batches")
    title("Recipes")
    sec = sections("rec_sec", ["Library", "New recipe", "Import", "Compare"])
    if sec == "Library":
        recipe_library()
    elif sec == "New recipe":
        if not locked("create a recipe"):
            recipe_form(None, st.session_state.get("rec_clone"))
    elif sec == "Import":
        recipe_import()
    else:
        recipe_compare()


def recipe_library():
    df = T("recipes")
    if df.empty:
        st.info("No recipes yet. Create the first one in New recipe.")
        return
    edit = st.session_state.get("rec_edit")
    if edit in set(df["id_recipe"]) and can_write():
        recipe_form(edit)
        return
    c = st.columns([2, 1])
    q = c[0].text_input("Search", placeholder="Name or style", key="rec_q")
    s = pick_in(c[1], "Style", ["All", *sorted(x for x in df["style"].unique() if x)], "rec_style")
    v = df
    if q:
        v = v[(v["name"] + " " + v["style"]).str.contains(q, case=False, regex=False)]
    if s != "All":
        v = v[v["style"] == s]
    if v.empty:
        st.caption("No recipe matches.")
        return
    by = {r["id_recipe"]: r for r in v.sort_values("name").to_dict("records")}
    rid = pick("Recipe", by, "rec_sel", lambda i: by[i]["name"] + (f", {by[i]['style']}" if by[i]["style"] else ""))
    r = by[rid]
    cost, bad = recipe_cost(rid)
    vol = num(r["batch_volume"])
    c = st.columns(6)
    for col, (k, x) in zip(c, [("OG", f"{fmt(r['og'], 1)} °P"), ("FG", f"{fmt(r['fg'], 1)} °P"), ("ABV", f"{fmt(abv(r['og'], r['fg']), 1)} %"), ("IBU", fmt(r["ibus"]) or "0"), ("Batch", f"{fmt(vol)} L"), ("Cost per liter", money(cost / vol, 2) if vol else "Unknown")]):
        col.metric(k, x)
    ing = Ing()
    a, b = st.columns([3, 2], gap="large")
    with a:
        h("Ingredients")
        it = recipe_items(rid)
        ids = list(it["ing"])
        it = it.assign(ingredient_name=[ing.label(i) if i in ing.by else n for i, n in zip(ids, it["ingredient_name"])])
        cst = [(convert(num(q), u, ing.unit(i)) or 0) * ing.cost(i) for q, u, i in zip(it["quantity"], it["unit"], ids)]
        stk = [f"{fmt(ing.by[i]['stock'])} {ing.unit(i)}" if i in ing.by else "Not registered" for i in ids]
        table(it.assign(c=cst, s=stk), {"ingredient_name": ("Ingredient", "t"), "quantity": ("Qty", "n2"), "unit": ("Unit", "t"), "s": ("In stock", "t"), "c": (f"Cost, {CUR}", "n0")}, empty="This recipe has no ingredients.")
    with b:
        e = num(r["ebc"])
        h("About")
        st.html(f"<div style='display:flex;gap:.6rem;align-items:center;color:var(--ink)'><span style='width:2.6rem;height:2.6rem;border-radius:50%;background:{beer_color(e)};border:1px solid var(--ink)'></span><span>{fmt(e) or 'No'} EBC<br><span style='color:var(--muted)'>{esc(r['brewery_name'])}{', ' if r['brewery_name'] else ''}{fmt(r['efficiency'])} % efficiency</span></span></div>")
        if r["description"]:
            st.text(r["description"])
    if can_write():
        with st.container(horizontal=True):
            if st.button("Plan a batch", type="primary", icon=":material/event:"):
                st.session_state.update(_goto_new=rid)
                st.switch_page(PAGES["production"])
            if st.button("Edit", icon=":material/edit:", key="rec_editb"):
                clear_lines(f"rec_{rid}")
                st.session_state["rec_edit"] = rid
                st.rerun()
            if st.button("Duplicate", icon=":material/content_copy:"):
                clear_lines("rec_new")
                st.session_state.update(rec_clone=rid, _goto_rec="New recipe")
                st.rerun()
            used = (T("production_batches").query("recipe_id == @rid")["status"].str.lower().isin(CLOSED) == False).sum()  # noqa: E712
            if confirm("Delete", f"Delete {r['name']} and its ingredient list? Batches already brewed stay in the history.", f"rdel_{rid}", "Delete recipe", icon=":material/delete:", disabled=bool(used), help="An active batch uses this recipe" if used else None):
                def go_():
                    with tx() as t:
                        t.delete_where("recipe_items", "recipe_id", rid)
                        t.delete("recipes", rid)
                act(go_, f"{r['name']} deleted.")


@st.fragment
def recipe_form(rid, clone=None):
    src = rid or clone
    df = T("recipes").set_index("id_recipe")
    r = df.loc[src].to_dict() if src in df.index else {}
    k = f"rec_{rid}" if rid else f"rec_new_{clone or ''}"
    if rid:
        h(f"Edit {r['name']}")
    c = st.columns([2, 1.4, 1.6])
    name = c[0].text_input("Name", r.get("name", "") + (" (copy)" if clone and not rid else ""), key=f"{k}_n")
    styles = list(dict.fromkeys([*STYLES, *[s for s in df["style"] if s]]))
    style = c[1].selectbox("Style", styles, index=styles.index(r["style"]) if r.get("style") in styles else 0, accept_new_options=True, key=f"{k}_s")
    br = T("breweries")
    bn = dict(zip(br["id_brewery"], br["name"]))
    bid = c[2].selectbox("Brewery", list(bn), format_func=bn.get, index=list(bn).index(r["brewery_id"]) if r.get("brewery_id") in bn else (0 if bn else None), key=f"{k}_b")
    c = st.columns(6)
    g = lambda col, lab, kk, dv, stp, mx=None: col.number_input(lab, min_value=0.0, max_value=mx, value=num(r.get(kk), dv), step=stp, key=f"{k}_{kk}")  # noqa: E731
    vol, eff = g(c[0], "Batch, L", "batch_volume", 1000.0, 10.0), g(c[1], "Efficiency, %", "efficiency", 85.0, 1.0, 100.0)
    tdays = st.number_input("Days in the tank, brew to empty", min_value=0, value=int(num(r.get("tank_days"))), step=1, key=f"{k}_td", help="Used by Planning. At 0, it uses how long earlier batches took, or 21 days")
    og, fg = g(c[2], "OG, °P", "og", 12.0, 0.1, 45.0), g(c[3], "FG, °P", "fg", 2.5, 0.1, 30.0)
    ibu, ebc = g(c[4], "IBU", "ibus", 25.0, 1.0), g(c[5], "Color, EBC", "ebc", 8.0, 1.0)
    desc = st.text_area("Description", r.get("description", ""), key=f"{k}_d", height=90)
    ing = Ing()
    init = [{"item": x["ing"], "qty": num(x["quantity"]), "unit": x["unit"]} for x in recipe_items(src).to_dict("records")] if src else None
    # quantidades ficam na unidade do cadastro do ingrediente
    for x in init or []:
        q = convert(x["qty"], x["unit"], ing.unit(x["item"])) if x["item"] in ing.by else None
        if q is not None:
            x["qty"] = round(q, 4)
    h("Ingredients")

    def hint(i, q):
        return (f"{money(q * ing.cost(i), 2)}." if q else "", False) if i in ing.by else ("not registered in Ingredients", True)
    ls = lines(k, ing.opts, ing.label, ing.unit, init, hint=hint)
    seen = [x["item"] for x in ls]
    twice = list(dict.fromkeys(ing.label(i) for i in seen if seen.count(i) > 1))
    if twice:
        st.warning(f"On more than one line: {', '.join(twice)}. That's fine for hops added at different times. If a line is left over from an earlier save, remove it with the x.")
    cost = sum(x["qty"] * ing.cost(x["item"]) for x in ls)
    st.write(f"**{fmt(abv(og, fg), 1)} %** ABV. Materials **{money(cost)}**" + (f", **{money(cost / vol, 2)}** per liter." if vol else "."))
    with st.container(horizontal=True):
        if st.button("Save recipe", type="primary", key=f"{k}_go"):
            d = {"name": name, "style": style, "batch_volume": vol, "efficiency": eff, "og": og, "fg": fg, "ibus": ibu, "ebc": ebc, "tank_days": tdays or None, "description": desc, "brewery_id": bid, "brewery_name": bn.get(bid, "")}

            def after(i):
                clear_lines(k)
                st.session_state.update(rec_edit=None, rec_clone=None, _goto_rec="Library", _rec_sel=i)
            act(lambda: save_recipe(rid, d, [{"id": x["item"] if x["item"] in ing.by else "", "name": ing.by[x["item"]]["name"] if x["item"] in ing.by else x["item"][1:], "qty": x["qty"], "unit": x["unit"]} for x in ls]), f"{name} saved.", after)
        if (rid or clone) and st.button("Discard changes", key=f"{k}_cx"):
            clear_lines(k)
            st.session_state.update(rec_edit=None, rec_clone=None, _goto_rec="Library", **({"_rec_sel": src} if src else {}))
            st.rerun()


def recipe_import():
    if locked("import recipes"):
        return
    st.write("Upload an Excel or CSV file with one recipe per row, then match the columns. Ingredients are added later, in each recipe.")
    up = st.file_uploader("Recipe file", type=["xlsx", "csv"], key=f"ri_{st.session_state.get('ri_n', 0)}")
    if not up:
        return
    try:
        df = pd.read_csv(up, sep=None, engine="python") if up.name.lower().endswith(".csv") else pd.read_excel(up)
    except Exception:
        st.error("This file can't be read. Save it again as .xlsx or .csv and retry.")
        return
    st.dataframe(df.head(), hide_index=True)
    fields = {"name": "Name", "style": "Style", "batch_volume": "Batch, L", "og": "OG, °P", "fg": "FG, °P", "ibus": "IBU", "ebc": "EBC", "efficiency": "Efficiency, %", "description": "Description"}
    low = {str(c).lower().strip(): c for c in df.columns}
    c, m = st.columns(3), {}
    for i, (f, lab) in enumerate(fields.items()):
        opts = [None, *df.columns]
        guess = low.get(f) or low.get(f.rstrip("s")) or low.get(lab.split(",")[0].lower())
        m[f] = c[i % 3].selectbox(lab + (" (required)" if i < 5 else ""), opts, index=opts.index(guess) if guess in opts else 0, format_func=lambda x: "Not in the file" if x is None else str(x), key=f"rim_{f}")
    if st.button("Import recipes", type="primary"):
        def save():
            if any(m[f] is None for f in list(fields)[:5]):
                raise UserError("Match all the required columns.")
            have = {norm(x) for x in T("recipes")["name"]}
            rows = []
            for r in df.to_dict("records"):
                if not txt(r[m["name"]]) or norm(r[m["name"]]) in have:
                    continue
                d = {f: (txt(r[c_]) if f in {"name", "style", "description"} else num(r[c_])) for f, c_ in m.items() if c_ is not None}
                rows.append({**d, "abv": round(abv(d["og"], d["fg"]), 2)})
            if not rows:
                raise UserError("Nothing to import. These recipes already exist or have no name.")
            with tx() as t:
                t.insert_many("recipes", rows)
            return len(rows)
        act(save, lambda n: f"{plural(n, 'recipe')} imported.", lambda _: st.session_state.update(ri_n=st.session_state.get("ri_n", 0) + 1))


def recipe_compare():
    df = T("recipes")
    if df.empty:
        st.info("Create recipes to compare them.")
        return
    ci = [recipe_cost(i) for i in df["id_recipe"]]
    df = df.assign(abv=[abv(a, b) for a, b in zip(df["og"], df["fg"])], cost=[c for c, _ in ci], miss=[", ".join(b) for _, b in ci])
    df["cpl"] = df["cost"] / df["batch_volume"].where(df["batch_volume"] > 0)
    df["bugu"] = df["ibus"] / (df["og"].where(df["og"] > 0) * 4.04)
    table(df.sort_values("cpl", ascending=False), {"name": ("Recipe", "t"), "style": ("Style", "t"), "og": ("OG, °P", "n1"), "fg": ("FG, °P", "n1"), "abv": ("ABV, %", "n1"), "ibus": ("IBU", "n0"), "bugu": ("BU:GU", "n2"), "ebc": ("EBC", "n0"), "batch_volume": ("Batch, L", "n0"), "cost": (f"Materials, {CUR}", "n0"), "cpl": (f"{CUR} per L", "n2"), "miss": ("Not registered", "t")})
    v = df[df["cpl"].notna()].nlargest(15, "cpl")
    if len(v):
        h(f"Materials per liter, {CUR}")
        hbar(v["name"], v["cpl"], "rc_cost", CUR, 2)


# ---------- Ingredientes ----------
CATS = ["Fermentable", "Hops", "Yeast", "Packaging", "Process", "Spice", "Fruit", "Other"]
UNITS = ["kg", "g", "L", "mL", "unit", "pkg", "lb", "oz"]


def page_ingredients():
    need("ingredients", "stock_movements", "suppliers", "recipe_items", "composite_product_items")
    title("Ingredients")
    sec = sections("ing_sec", ["Stock", "Add ingredient", "Adjust stock", "History", "Value"])
    {"Stock": ing_stock, "Add ingredient": lambda: None if locked("add an ingredient") else ing_form(None), "Adjust stock": ing_adjust, "History": ing_history, "Value": ing_value}[sec]()


def ing_stock():
    df = ingredients()
    if df.empty:
        st.info("No ingredients yet. Add the first one in Add ingredient.")
        return
    c = st.columns([2, 1.3, 1.3, 1], vertical_alignment="bottom")
    q = c[0].text_input("Search", placeholder="Name, manufacturer or lot", key="ing_q")
    cat = pick_in(c[1], "Category", ["All", *sorted(x for x in df["category"].unique() if x)], "ing_cat")
    sup = pick_in(c[2], "Supplier", ["All", *sorted(x for x in df["supplier_name"].unique() if x)], "ing_sup")
    low = c[3].toggle("Below minimum", key="ing_low")
    v = df
    if q:
        v = v[(v["name"] + " " + v["manufacturer"] + " " + v["lot_number"]).str.contains(q, case=False, regex=False)]
    if cat != "All":
        v = v[v["category"] == cat]
    if sup != "All":
        v = v[v["supplier_name"] == sup]
    if low:
        v = v[v["low"]]
    c = st.columns(3)
    c[0].metric("Items", len(v))
    c[1].metric("Stock value", money(v["value"].sum()))
    c[2].metric("Below minimum", int(v["low"].sum()))
    state = ["Negative" if s < 0 else "Out" if s == 0 else "Low" if lo else "OK" for s, lo in zip(v["stock"], v["low"])]
    spec = {"name": ("Ingredient", "t"), "manufacturer": ("Manufacturer", "t"), "category": ("Category", "t"), "stock": ("Stock", "n2"), "unit": ("Unit", "t"), "low_stock_threshold": ("Minimum", "n1"), "state": ("Level", "t"), "cost": (f"{CUR} per unit", "n2"), "value": (f"Value, {CUR}", "n0"), "lot_number": ("Lot", "t"), "expiry_date": ("Expires", "date")}
    v = v.assign(state=state).sort_values(["category", "name"])
    table(v, spec, empty="No ingredient matches.")
    if len(v):
        csv_button(v[list(spec)], "ingredient_stock.csv", "ing_csv")
        if can_write():
            by = {r["id_ingredient"]: r for r in v.to_dict("records")}
            ing = Ing()
            i = pick("Edit an ingredient", [None, *by], "ing_edit", lambda x: "Choose" if x is None else ing.label(x))
            if i:
                ing_form(i)


def ing_form(iid):
    r = ingredients().set_index("id_ingredient").loc[iid].to_dict() if iid else {}
    sup = T("suppliers")
    sn = dict(zip(sup["id_supplier"], sup["name"]))
    cats = list(dict.fromkeys([*CATS, *[c for c in T("ingredients")["category"] if c]]))
    units = list(dict.fromkeys([*UNITS, *([r["unit"]] if r.get("unit") else [])]))
    cur_sup = r.get("supplier_id") if r.get("supplier_id") in sn else next((i for i, n in sn.items() if norm(n) == norm(r.get("supplier_name"))), None)
    with st.form(f"ing_{iid}_{st.session_state.get('ing_n', 0)}"):
        c = st.columns(3)
        name = c[0].text_input("Name", r.get("name", ""))
        mfg = c[1].text_input("Manufacturer", r.get("manufacturer", ""))
        s = c[2].selectbox("Supplier", list(sn), format_func=sn.get, index=list(sn).index(cur_sup) if cur_sup else None, placeholder="Choose")
        c = st.columns(4)
        cat = c[0].selectbox("Category", cats, index=cats.index(r["category"]) if r.get("category") in cats else 0, accept_new_options=True)
        unit = c[1].selectbox("Unit", units, index=units.index(r["unit"]) if r.get("unit") in units else 0, help="Changing between kg and g, or L and mL, converts the stock, the minimum and the cost" if iid else None)
        mini = c[2].number_input("Minimum stock", min_value=0.0, value=num(r.get("low_stock_threshold")), step=1.0)
        alpha = c[3].number_input("Alpha acid, %", min_value=0.0, max_value=100.0, value=min(num(r.get("alpha_acid")), 100.0), step=0.1, help="For hops")
        c = st.columns(4)
        lot = c[0].text_input("Lot", r.get("lot_number", ""))
        exp = c[1].date_input("Expires", as_date(r.get("expiry_date")), help="Leave empty if it doesn't expire")
        if iid:
            c[2].metric("Cost from purchases", money(r["unit_cost"] if r["unit_cost"] == r["unit_cost"] else 0, 2))
            man = c[3].number_input("Manual cost", min_value=0.0, value=num(r["unit_cost_manual"], None) if num(r["use_manual_cost"]) > 0 else None, step=0.1, placeholder="Use cost from purchases", help="When filled, this replaces the calculated cost everywhere")
        else:
            qty = c[2].number_input("Stock you have now", min_value=0.0, step=1.0)
            cost = c[3].number_input(f"Cost per unit, {CUR}", min_value=0.0, step=0.1, help="Starting cost. Purchases update it later")
        notes = st.text_area("Notes", r.get("notes", ""), height=70)
        go_ = st.form_submit_button("Save changes" if iid else "Add ingredient", type="primary")
    if go_:
        def save():
            n = re.sub(r"\s+", " ", name).strip()
            if not n:
                raise UserError("Give the ingredient a name.")
            df = T("ingredients")
            if ((df["name"].map(norm) == norm(n)) & (df["id_ingredient"] != (iid or ""))).any():
                raise UserError(f"{n} already exists. Use a different name.")
            d = {"name": n, "manufacturer": mfg.strip(), "category": cat, "unit": unit, "low_stock_threshold": mini, "alpha_acid": alpha, "lot_number": lot, "expiry_date": exp, "supplier_id": s, "supplier_name": sn.get(s, ""), "notes": notes}
            with tx() as t:
                if not iid:
                    i = t.insert("ingredients", {**d, "stock": 0, "unit_cost": cost, "use_manual_cost": 0, "status": "Active"})
                    move_stock(t, [({**d, "id_ingredient": i}, qty)], reason="Opening Stock", source="Opening Balance", ref_table="ingredients", ref_id=i)
                    return n
                d.update(use_manual_cost=1 if man else 0, unit_cost_manual=man or None, manual_cost_updated=now() if man else None)
                if unit != r["unit"]:
                    f = convert(1, r["unit"], unit)
                    if f:
                        cur = t.get("ingredients", iid)
                        d.update(stock=num(cur["stock"]) * f, unit_cost=num(cur["unit_cost"]) / f)
                        if mini == num(r["low_stock_threshold"]):
                            d["low_stock_threshold"] = mini * f
                        if man and man == num(r["unit_cost_manual"]):
                            d["unit_cost_manual"] = man / f
                t.update("ingredients", iid, d)
                t.rename(r["name"], n, "recipe_items.ingredient_name", "purchase_order_items.ingredient", "stock_movements.ingredient_name", "production_consumptions.ingredient_name")
                if r["name"] != n:
                    t.touched.add("composite_product_items")
                    t.c.execute(text("UPDATE composite_product_items SET component_name = :n WHERE component_name = :o AND LOWER(COALESCE(component_type, '')) <> 'beer'"), {"n": n, "o": r["name"]})
            return n
        act(save, lambda n: f"{n} saved.", lambda _: st.session_state.update(ing_n=st.session_state.get("ing_n", 0) + 1))
    if iid:
        k = norm(r["name"])
        rec = T("recipe_items")
        rec = rec[rec["ingredient_name"].map(norm) == k]
        pro = T("composite_product_items")
        pro = pro[(pro["component_name"].map(norm) == k) & (pro["component_type"].str.lower() != "beer")]
        used = len(rec) + len(pro)
        if confirm("Delete ingredient", f"Delete {r['name']}? Its stock history stays.", f"idel_{iid}", "Delete", icon=":material/delete:", disabled=bool(used), help="Used in a recipe or product. Remove it there first" if used else None):
            def go2():
                with tx() as t:
                    t.delete("ingredients", iid)
            act(go2, f"{r['name']} deleted.")


def ing_adjust():
    if locked("adjust stock"):
        return
    ing = Ing()
    if not ing.opts:
        st.info("Add an ingredient first.")
        return
    i = pick("Ingredient", ing.opts, "adj_i", ing.label)
    r = ing.by[i]
    st.write(f"Stock now: **{fmt(r['stock'])} {r['unit']}**")
    mode = st.radio("What are you recording?", ["Count", "Add", "Remove"], captions=["I counted it, set the stock to this number", "More came in, without a purchase", "Waste, sample or other use"], horizontal=True, key="adj_m")
    step, f = step_for(r["unit"])
    with st.form(f"adj_{i}_{mode}_{st.session_state.get('adj_n', 0)}"):
        c = st.columns([1, 1, 2])
        q = c[0].number_input(("Counted" if mode == "Count" else "Quantity") + f", {r['unit']}", min_value=0.0, value=max(r["stock"], 0.0) if mode == "Count" else 0.0, step=step, format=f)
        d = c[1].date_input("Date", today())
        notes = c[2].text_input("Reason")
        go_ = st.form_submit_button("Save adjustment", type="primary")
    if go_:
        def save():
            with tx() as t:
                have = num(t.get("ingredients", i).get("stock"))
                delta = q - have if mode == "Count" else (q if mode == "Add" else -q)
                if abs(delta) < 1e-9:
                    raise UserError("The stock already has this number." if mode == "Count" else "Enter a quantity.")
                if mode == "Remove" and have + delta < -1e-9:
                    raise UserError(f"You only have {fmt(have)} {r['unit']}.")
                move_stock(t, [(r, delta)], reason="Stock Count" if mode == "Count" else "ADJUSTMENT", ref_table="manual", notes=notes, movement_date=d)
            return delta
        act(save, lambda x: f"{r['name']}: {'+' if x > 0 else ''}{fmt(x)} {r['unit']}.", lambda _: st.session_state.update(adj_n=st.session_state.get("adj_n", 0) + 1))


def ing_history():
    mv = T("stock_movements")
    if mv.empty:
        st.info("Purchases, brews, kegging and adjustments will show up here.")
        return
    c = st.columns([2, 1, 1.4])
    names = c[0].multiselect("Ingredient", sorted(x for x in mv["ingredient_name"].unique() if x), key="mv_i")
    di = c[1].selectbox("Direction", ["All", "IN", "OUT"], key="mv_d")
    d0, d1 = period(c[2], "mv_p")
    v = between(mv, "movement_date", d0, d1)
    if names:
        v = v[v["ingredient_name"].isin(names)]
    if di != "All":
        v = v[v["direction"].str.upper() == di]
    v = v.iloc[::-1].sort_values("movement_date", ascending=False, kind="stable")
    spec = {"movement_date": ("Date", "date"), "ingredient_name": ("Ingredient", "t"), "delta_qty": ("Change", "n2"), "unit": ("Unit", "t"), "reason": ("Reason", "t"), "source": ("From", "t"), "destination": ("To", "t"), "order_number": ("Order", "t"), "created_by": ("By", "t"), "notes": ("Notes", "t")}
    table(v, spec, empty="No movement in this period.")
    if len(v):
        csv_button(v[list(spec)], "stock_history.csv", "mv_csv")
        if can_write():
            with st.expander("Delete a movement"):
                st.write("Use this only for a wrong adjustment. Deleting a movement made by a purchase or a brew doesn't delete the purchase or the brew; for those, use Corrections in Purchases or Undo in Production.")
                by = {r["id_stock_move"]: f"{day(r['movement_date'])}, {r['ingredient_name']}, {fmt(r['delta_qty'])} {r['unit']}, {r['reason']}" for r in v.head(300).to_dict("records")}
                m = pick("Movement", by, "mv_del", by.get)
                rev = st.checkbox("Also reverse its effect on the stock", True, key="mv_rev")
                if confirm("Delete movement", by[m], "mv_x", "Delete", icon=":material/delete:"):
                    def go_():
                        with tx() as t:
                            x = t.get("stock_movements", m)
                            t.delete("stock_movements", m)
                            r = ing_row(x["ingredient_name"], x.get("ingredient_id"), ing_index(), ing_ids())
                            if rev and r:
                                t.touched.add("ingredients")
                                t.c.execute(text(f"UPDATE ingredients SET stock = COALESCE(stock, 0) - :d WHERE {t.db.pk['ingredients']} = :i"), {"d": num(x["delta_qty"]), "i": t.db.key("ingredients", r["id_ingredient"])})
                    act(go_, "Movement deleted.")


def ing_value():
    df = ingredients()
    if df.empty or df["value"].sum() <= 0:
        st.info("Stock values appear once ingredients have stock and cost.")
        return
    a, b = st.columns(2, gap="large")
    with a:
        h(f"By category, {CUR}")
        g = df.assign(category=df["category"].replace("", "No category")).groupby("category")["value"].sum().sort_values(ascending=False)
        hbar(g.index, g, "iv_c", CUR)
    with b:
        h(f"Top 10 ingredients, {CUR}")
        v = df.nlargest(10, "value")
        hbar(v["name"], v["value"], "iv_t", CUR)
    h("By manufacturer")
    g = df.assign(manufacturer=df["manufacturer"].replace("", "Not set")).groupby("manufacturer", as_index=False).agg(items=("name", "count"), value=("value", "sum")).sort_values("value", ascending=False)
    table(g, {"manufacturer": ("Manufacturer", "t"), "items": ("Items", "n0"), "value": (f"Value, {CUR}", "n0")})


# ---------- Filtros de período ----------
PERIODS = {"30 days": 30, "90 days": 90, "12 months": 365, "This year": "y", "All time": None, "Custom": "c"}


def period(where, key, default="12 months"):
    with where:
        p = st.selectbox("Period", list(PERIODS), index=list(PERIODS).index(default), key=key)
        v = PERIODS[p]
        if v == "c":
            r = st.date_input("From and to", (today() - timedelta(days=30), today()), key=f"{key}_c")
            return (r[0], r[1]) if len(r) == 2 else (r[0] if r else today(), today())
    if v == "y":
        return date(today().year, 1, 1), date(today().year, 12, 31)
    return (None, None) if v is None else (today() - timedelta(days=v), today())


def between(df, col, d0, d1):
    """Filtra por data, incluindo o último dia inteiro."""
    if d0 is None:
        return df
    return df[(df[col] >= pd.Timestamp(d0)) & (df[col] < pd.Timestamp(d1) + pd.Timedelta(days=1))]


# ---------- Compras ----------
def page_purchases():
    need("purchase_orders", "purchase_order_items", "purchases", "ingredients", "suppliers", "stock_movements")
    title("Purchases")
    sec = sections("pur_sec", ["New purchase", "On order", "History", "Suppliers", "Reports"])
    {"New purchase": new_purchase, "On order": on_order_sec, "History": purchase_history, "Suppliers": suppliers_sec, "Reports": purchase_reports}[sec]()


def supplier_fields(r, key):
    c = st.columns(3)
    d = {"name": c[0].text_input("Name", r.get("name", ""), key=f"{key}_n"), "contact_person": c[1].text_input("Contact", r.get("contact_person", ""), key=f"{key}_c"),
         "status": c[2].selectbox("Status", ["Active", "Inactive"], index=int(r.get("status") == "Inactive"), key=f"{key}_s"),
         "email": c[0].text_input("Email", r.get("email", ""), key=f"{key}_e"), "phone": c[1].text_input("Phone", r.get("phone", ""), key=f"{key}_p"), "website": c[2].text_input("Website", r.get("website", ""), key=f"{key}_w"),
         "address": c[0].text_input("Address", r.get("address", ""), key=f"{key}_a"), "city": c[1].text_input("City", r.get("city", ""), key=f"{key}_ci"), "country": c[2].text_input("Country", r.get("country", ""), key=f"{key}_co")}
    d["lead_days"] = st.number_input("Delivery time, days", min_value=0, value=int(num(r.get("lead_days"), 7) or 7), key=f"{key}_ld", help="Used to tell you when to place the order")
    d["notes"] = st.text_area("Notes", r.get("notes", ""), key=f"{key}_no", height=70)
    return d


def save_named(table_, pk, d, cascade=()):
    """Salva um cadastro simples (fornecedor, cliente, depósito) e propaga a troca de nome."""
    d = {**d, "name": d["name"].strip()}
    if not d["name"]:
        raise UserError("Fill in the name.")
    df = T(table_)
    if ((df["name"].map(norm) == norm(d["name"])) & (df[PK[table_]] != (pk or ""))).any():
        raise UserError(f"{d['name']} already exists.")
    with tx() as t:
        if pk:
            t.rename(df.set_index(PK[table_]).loc[pk, "name"], d["name"], *cascade)
            t.update(table_, pk, d)
            return pk
        return t.insert(table_, d)


SUP_CASCADE = ("ingredients.supplier_name", "ingredients.supplier", "purchase_orders.supplier")


@st.fragment
def new_purchase():
    if locked("record a purchase"):
        return
    sup = T("suppliers")
    names = [n for n, s in zip(sup["name"], sup["status"]) if s.lower() != "inactive" and n]
    n_ = st.session_state.get("po_n", 0)
    c = st.columns([2, 1.2, 1.2, 1.2])
    s = pick_in(c[0], "Supplier", names, "po_sup", index=None, placeholder="Choose") if names else None
    kind = c[1].selectbox("Type", ["Purchase", "Ordered", *TX_TYPES[1:]], key=f"po_kind_{n_}", format_func=lambda x: "Ordered, not here yet" if x == "Ordered" else x, help="Purchase adds to stock. Ordered waits in On order until it arrives. Return, Sample, Adjustment and Other take from stock.")
    no = c[2].text_input("Order number", key=f"po_no_{n_}")
    d = c[3].date_input("Date", today(), key=f"po_d_{n_}")
    with st.popover("New supplier", icon=":material/add:"):
        nm = st.text_input("Supplier name", key=f"po_ns_{len(sup)}")
        if st.button("Add supplier", type="primary"):
            act(lambda: save_named("suppliers", None, {"name": nm, "status": "Active"}), lambda _: f"{nm} added.", lambda _: st.session_state.update(_po_sup=nm.strip()))
    if not s:
        st.caption("Choose a supplier to see its ingredients.")
        return
    i_sup = dict(zip(sup["name"], sup["id_supplier"])).get(s)
    everything = st.toggle("Show ingredients from all suppliers", key="po_all")
    ing = Ing(None if everything else lambda r: r["supplier_id"] == i_sup or norm(r["supplier_name"]) == norm(s))
    if not ing.opts:
        st.info(f"No ingredient is linked to {s}. Turn on the option above, or set the supplier in Ingredients.")
        return
    last = last_prices()
    key = f"po_{i_sup}_{n_}"
    ls = lines(key, ing.opts, ing.label, ing.unit, price=lambda i: num(last.get(ing.by[i]["name"])), hint=lambda i, q: (f"{fmt(ing.by[i]['stock'])} {ing.unit(i)} in stock.", False), price_label=f"Price per unit, {CUR}")
    st.caption("The price starts as the last one you paid.")
    fr, by = 0.0, "Quantity"
    exp = st.date_input("Arrives on", today() + timedelta(days=int(num(dict(zip(sup["name"], sup["lead_days"])).get(s), 7) or 7)), key=f"po_ex_{n_}_{i_sup}", width=220) if kind == "Ordered" else None
    if kind == "Purchase":
        ls = lot_fields(ls, key, ing.label)
        c = st.columns([1, 2, 2], vertical_alignment="bottom")
        fr = c[0].number_input(f"Freight, {CUR}", min_value=0.0, step=10.0, key=f"po_f_{n_}")
        if fr:
            by = c[1].radio("Split freight by", ["Quantity", "Value"], horizontal=True, key=f"po_by_{n_}")
            if by == "Quantity" and len({x["unit"] for x in ls}) > 1:
                st.warning("These items use different units, so 1 g pays the same freight as 1 kg. Splitting by value is fairer here.")
    notes = st.text_input("Notes", key=f"po_nt_{n_}")
    pl = purchase_lines(ls, fr, by)
    if pl:
        table(pd.DataFrame([{"i": ing.label(x["item"]), "q": x["qty"], "u": x["unit"], "p": x["price"], "f": x["freight"], "e": x["eff"], "t": x["total"]} for x in pl]),
              {"i": ("Ingredient", "t"), "q": ("Qty", "n2"), "u": ("Unit", "t"), "p": ("Price", "n2"), "f": ("Freight per unit", "n3"), "e": ("Real cost per unit", "n3"), "t": (f"Total, {CUR}", "n2")})
        st.write(f"Order total **{money(sum(x['total'] for x in pl), 2)}**, freight included.")
    if st.button({"Purchase": "Record purchase", "Return": "Record return", "Ordered": "Save order"}.get(kind, "Record"), type="primary", key="po_go"):
        def save():
            if not pl:
                raise UserError("Add at least one item with a quantity.")
            po = T("purchase_orders")
            if no.strip() and ((po["order_number"] == no.strip()) & (po["supplier"] == s) & (po["transaction_type"] == kind)).any():
                raise UserError(f"Order {no.strip()} from {s} is already recorded. Check History.")
            if kind == "Ordered":
                return place_order(s, no.strip(), d, exp, notes, ing.rows(pl))
            return save_purchase(kind, s, no.strip(), d, fr, notes, ing.rows(pl))
        act(save, lambda i: f"Order {no or '#' + i} saved. Receive it in On order when it arrives." if kind == "Ordered" else f"{kind} {no or '#' + i} recorded and stock updated.", lambda _: (clear_lines(key), st.session_state.update(po_n=n_ + 1)))


def purchase_history():
    df = purchases_flat()
    if df.empty:
        st.info("Recorded purchases appear here.")
        return
    c = st.columns([1.2, 1.2, 1.4, 1.2])
    d0, d1 = period(c[0], "ph_p")
    k = pick_in(c[1], "Type", ["All", *sorted(x for x in df["transaction_type"].dropna().unique() if x)], "ph_k")
    s = pick_in(c[2], "Supplier", ["All", *sorted(x for x in df["supplier"].dropna().unique() if x)], "ph_s")
    i = pick_in(c[3], "Ingredient", ["All", *sorted(x for x in df["ingredient"].dropna().unique() if x)], "ph_i")
    v = between(df, "date", d0, d1)
    for col, x in (("transaction_type", k), ("supplier", s), ("ingredient", i)):
        if x != "All":
            v = v[v[col] == x]
    if v.empty:
        st.caption("No purchase matches these filters.")
        return
    c = st.columns(3)
    c[0].metric("Orders", v["id_purchase_order"].nunique())
    c[1].metric("Net spend", money(v["spend"].sum()), help="Purchases minus returns, freight included")
    c[2].metric("Lines", len(v))
    g = v.groupby("id_purchase_order", as_index=False).agg(date=("date", "first"), supplier=("supplier", "first"), order_number=("order_number", "first"), kind=("transaction_type", "first"), n=("ingredient", "count"), freight=("freight_total", "first"), spend=("spend", "sum")).sort_values("date", ascending=False)
    table(g, {"date": ("Date", "date"), "supplier": ("Supplier", "t"), "order_number": ("Order", "t"), "kind": ("Type", "t"), "n": ("Items", "n0"), "freight": (f"Freight, {CUR}", "n0"), "spend": (f"Total, {CUR}", "n2")})
    csv_button(v[["date", "transaction_type", "supplier", "order_number", "ingredient", "quantity", "unit", "unit_price", "freight_per_unit", "effective_unit_cost", "spend", "notes"]], "purchases.csv", "ph_csv")
    by = {r["id_purchase_order"]: r for r in g.to_dict("records") if r["id_purchase_order"]}
    if not by:
        return
    h("Order details")
    o = pick("Order", by, "ph_o", lambda x: f"{day(by[x]['date'])}, {by[x]['supplier']}, {by[x]['order_number'] or '#' + x}, {by[x]['kind'].lower()}")
    it = df[df["id_purchase_order"] == o]
    table(it, {"ingredient": ("Ingredient", "t"), "quantity": ("Qty", "n2"), "unit": ("Unit", "t"), "unit_price": ("Price", "n2"), "freight_per_unit": ("Freight per unit", "n3"), "effective_unit_cost": ("Real cost per unit", "n3"), "spend": (f"Total, {CUR}", "n2")})
    if txt(it.iloc[0]["notes"]):
        st.caption(it.iloc[0]["notes"])
    if can_write() and by[o]["kind"] == "Purchase":
        purchase_correction(o, it)


@st.fragment
def purchase_correction(o, it):
    """Devolução, anulação ou ajuste. O pedido original nunca é apagado."""
    df = purchases_flat()
    back = df[(df["corrects_id"] == o) & (df["transaction_type"] == "Return")].groupby("ingredient")["quantity"].sum()
    ing, left = Ing(), {}
    for r in it.to_dict("records"):
        i = ing.key(r["ingredient"])
        x = left.setdefault(i, {"q": 0.0, "price": num(r["unit_price"]), "eff": 0.0, "v": 0.0})
        x["q"] += num(r["quantity"])
        x["v"] += num(r["quantity"]) * num(r["effective_unit_cost"])
    for i, x in left.items():
        x["eff"] = x["v"] / x["q"] if x["q"] else 0
        x["q"] -= num(back.get(ing.by[i]["name"])) if i in ing.by else 0
    with st.expander("Correct this order"):
        if not any(x["q"] > 1e-9 for x in left.values()):
            st.write("Everything in this order was already returned.")
            return
        mode = st.radio("What happened?", ["Return", "Void", "Adjustment"], captions=["Some items went back to the supplier", "The whole order was a mistake. Reverses stock, cost and freight", "The quantity received was different. Changes stock only, not the cost"], key=f"cm_{o}")
        c = st.columns([1, 1.2, 2])
        d = c[0].date_input("Date", today(), key=f"cd_{o}")
        ref0 = it.iloc[0]["order_number"] or o
        no = c[1].text_input("Reference", f"{ {'Return': 'RETURN', 'Void': 'VOID', 'Adjustment': 'ADJ'}[mode] }-{ref0}", key=f"cr_{o}_{mode}")
        notes = c[2].text_input("Notes", key=f"cn_{o}")
        key = f"corr_{o}_{mode}"
        if mode == "Void":
            ls = [{"item": i, "qty": x["q"], "price": x["price"]} for i, x in left.items() if x["q"] > 1e-9]
            st.write("Takes out of stock: " + "; ".join(f"{fmt(x['qty'])} {ing.unit(x['item'])} {ing.label(x['item'])}" for x in ls) + ".")
        else:
            way = st.radio("The stock should", ["go down", "go up"], horizontal=True, key=f"cw_{o}") if mode == "Adjustment" else "go down"
            ls = lines(key, [i for i in left if i in ing.by], ing.label, ing.unit, hint=lambda i, q: (f"Up to {fmt(left[i]['q'])} can go back.", q > left[i]["q"] + 1e-9) if mode == "Return" else ("", False))
        if st.button(f"Record {mode.lower()}", type="primary", key=f"cg_{o}_{mode}"):
            def save():
                if not ls:
                    raise UserError("Add at least one item with a quantity.")
                tot = {}
                for x in ls:
                    tot[x["item"]] = tot.get(x["item"], 0) + x["qty"]
                if mode == "Return" and any(q > left[i]["q"] + 1e-9 for i, q in tot.items()):
                    raise UserError("You can't return more than was bought.")
                up = mode == "Adjustment" and way == "go up"
                out = [{**x, "qty": -x["qty"] if up else x["qty"], "freight": 0, "eff": left[x["item"]]["eff"], "price": left[x["item"]]["price"], "total": x["qty"] * (left[x["item"]]["eff"] if mode == "Void" else left[x["item"]]["price"])} for x in ls]
                return save_purchase("Adjustment" if mode == "Adjustment" else "Return", it.iloc[0]["supplier"], no, d, 0, notes or f"{mode} of order {ref0} (ID {o})", ing.rows(out), corrects=o)
            act(save, f"{mode} recorded and stock updated.", lambda _: clear_lines(key))


def suppliers_sec():
    df = T("suppliers")
    q = st.text_input("Search", placeholder="Name, contact or email", key="sup_q")
    v = df[(df["name"] + " " + df["contact_person"] + " " + df["email"]).str.contains(q, case=False, regex=False)] if q else df
    table(v.sort_values("name"), {"name": ("Supplier", "t"), "contact_person": ("Contact", "t"), "email": ("Email", "t"), "phone": ("Phone", "t"), "city": ("City", "t"), "country": ("Country", "t"), "lead_days": ("Delivery, days", "n0"), "status": ("Status", "t"), "notes": ("Notes", "t")}, empty="No suppliers yet.")
    record_editor("suppliers", v, "supplier", supplier_fields, SUP_CASCADE,
                  lambda r: (T("purchase_orders")["supplier"] == r["name"]).any() or (T("ingredients")["supplier_id"] == r["id_supplier"]).any(), "It has purchases or ingredients. Set it to Inactive instead")


def record_editor(tb, df, noun, fields, cascade, used, why):
    """Adicionar, editar e excluir um cadastro simples."""
    if locked(f"edit {noun}s"):
        return
    by = {r[PK[tb]]: r for r in df.sort_values("name").to_dict("records")}
    i = pick(f"Add or edit a {noun}", [None, *by], f"ed_{tb}", lambda x: f"New {noun}" if x is None else by[x]["name"])
    r, n = by.get(i, {}), st.session_state.get(f"n_{tb}", 0)
    with st.form(f"f_{tb}_{i}_{n}"):
        d = fields(r, f"{tb}_{i}_{n}")
        go_ = st.form_submit_button(f"Save {noun}", type="primary")
    if go_:
        act(lambda: save_named(tb, i, d, cascade), f"{d['name']} saved.", lambda _: st.session_state.update({f"n_{tb}": n + 1}))
    if i:
        u = used(r)
        if confirm(f"Delete {noun}", f"Delete {r['name']}?", f"del_{tb}_{i}", "Delete", icon=":material/delete:", disabled=bool(u), help=why if u else None):
            def rm():
                with tx() as t:
                    t.delete(tb, i)
            act(rm, f"{r['name']} deleted.")


def purchase_reports():
    df = purchases_flat()
    df = df[df["date"].notna()]
    if df.empty:
        st.info("Record purchases to see spending and prices.")
        return
    c = st.columns([1.2, 2])
    kind = c[0].selectbox("Report", ["Spending", "Price history", "What to buy"], key="pr_k")
    if kind == "Spending":
        d0, d1 = period(c[1], "pr_p")
        v = between(df, "date", d0, d1)
        h(f"Net spend by month, {CUR}")
        month_bars(v, "date", {"spend": "Spend"}, "pr_m", CUR)
        a, b = st.columns(2, gap="large")
        with a:
            h(f"Suppliers, {CUR}")
            g = v.groupby("supplier")["spend"].sum().nlargest(10)
            hbar(g.index, g, "pr_s", CUR)
        with b:
            h(f"Ingredients, {CUR}")
            g = v.groupby("ingredient")["spend"].sum().nlargest(10)
            hbar(g.index, g, "pr_i", CUR)
    elif kind == "Price history":
        p = df[(df["transaction_type"] == "Purchase") & (df["effective_unit_cost"] > 0)]
        top = p.groupby("ingredient")["spend"].sum().sort_values(ascending=False).index.tolist()
        i = pick_in(c[1], "Ingredient", top, "pr_ing")
        s = p[p["ingredient"] == i].sort_values("date")
        u = s["unit"].iloc[-1] or "unit"
        ch = (s["effective_unit_cost"].iloc[-1] / s["effective_unit_cost"].iloc[0] - 1) * 100
        st.write(f"Last paid **{money(s['effective_unit_cost'].iloc[-1], 2)}** per {u}" + (f", {abs(ch):.0f} % {'more' if ch > 0 else 'less'} than the first purchase." if len(s) > 1 else "."))
        fig = go.Figure(go.Scatter(x=s["date"], y=s["effective_unit_cost"], mode="lines+markers", line=dict(width=2, color=SERIES[0]), marker_size=9, customdata=s[["supplier", "quantity"]], hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} " + CUR + "<br>%{customdata[0]}, %{customdata[1]} " + u + "<extra></extra>"))
        fig.update_yaxes(title=f"{CUR} per {u}, freight included", rangemode="tozero")
        chart(fig, "pr_t", 320)
    else:
        use = T("stock_movements")
        use = use[(use["movement_date"] >= pd.Timestamp(today() - timedelta(days=90))) & use["reason"].isin(["Brew", "Dry Hop", "Add Adjunct", "Kegging"]) | (use["reason"].str.startswith("Undo") & (use["movement_date"] >= pd.Timestamp(today() - timedelta(days=90))))]
        rate = (-use.groupby(use["ingredient_name"].map(norm))["delta_qty"].sum()).clip(lower=0) / 90
        v = ingredients()
        v = v[v["status"].str.lower() != "inactive"]
        v = v.assign(rate=lookup(v["name"].map(norm), rate))
        v["days"] = (v["stock"].clip(lower=0) / v["rate"].where(v["rate"] > 0)).clip(upper=999)
        v["month"] = v["rate"] * 30
        v["order"] = (v[["month", "low_stock_threshold"]].max(axis=1) + v["low_stock_threshold"] - v["stock"]).clip(lower=0)
        v["cost_"] = v["order"] * v["cost"]
        v = v[v["low"] | (v["days"] < 30)].sort_values("days", na_position="last")
        st.write("Ingredients below the minimum, or that run out within 30 days at the pace of the last 90 days. The suggestion covers one month of use plus the minimum.")
        spec = {"name": ("Ingredient", "t"), "supplier_name": ("Supplier", "t"), "stock": ("Stock", "n1"), "low_stock_threshold": ("Minimum", "n1"), "unit": ("Unit", "t"), "month": ("Use per month", "n1"), "days": ("Days left", "n0"), "order": ("Buy", "n1"), "cost_": (f"Estimate, {CUR}", "n0")}
        table(v, spec, empty="Nothing to buy. Stock covers the next 30 days.")
        if len(v):
            st.write(f"Estimated total **{money(v['cost_'].sum())}**.")
            csv_button(v[list(spec)], "to_buy.csv", "pr_b")


# ---------- Produtos ----------
def page_products():
    need("composite_products", "composite_product_items", "composite_inventory", "recipes", "ingredients", "deposits")
    title("Products")
    sec = sections("pro_sec", ["Stock", "Products", "Move stock", "Import stock"])
    {"Stock": fg_view, "Products": products_sec, "Move stock": fg_move, "Import stock": fg_import}[sec]()


def price_of(r):
    return num(r.get("manual_unit_price"))


def fg_view():
    g = on_hand()
    g = g[g["units"].abs() > 1e-9]
    if g.empty:
        st.info("No packaged beer in stock. Keg a batch in Production, or add opening stock in Move stock.")
        return
    g = g.assign(v=g["units"] * g["cost"].fillna(0), p=g["units"] * g["manual_unit_price"].fillna(0))
    c = st.columns(3)
    c[0].metric("Units", fmt(g["units"].sum()))
    c[1].metric("Value at cost", money(g["v"].sum()))
    c[2].metric("Value at list price", money(g["p"].sum()))
    pv = g.pivot_table(index=["composite_id", "name"], columns="warehouse", values="units", aggfunc="sum", fill_value=0)
    cols = list(pv.columns)
    pv["Total"] = pv.sum(axis=1)
    extra = g.drop_duplicates("composite_id").set_index("composite_id")
    pv = pv.reset_index()
    pv["cost"], pv["price"] = pv["composite_id"].map(extra["cost"]), pv["composite_id"].map(extra["manual_unit_price"])
    pv.columns = [str(c) for c in pv.columns]
    table(pv.sort_values("Total", ascending=False), {"name": ("Product", "t"), **{str(c): (str(c), "n0") for c in cols}, "Total": ("Total", "n0"), "cost": (f"Cost per unit, {CUR}", "n2"), "price": (f"List price, {CUR}", "n2")})
    if (g["units"] < 0).any():
        st.warning("Some products have negative stock. Correct them in Move stock: " + ", ".join(f"{r['name']} in {r['warehouse']}" for r in g[g["units"] < 0].to_dict("records")))
    with st.expander("Movements"):
        table(T("composite_inventory").iloc[::-1], {"movement_date": ("Date", "date"), "composite_name": ("Product", "t"), "warehouse": ("Warehouse", "t"), "quantity_units": ("Units", "n0"), "reason": ("Reason", "t"), "notes": ("Notes", "t")})


def products_sec():
    df = T("composite_products")
    by = {r["id_composite"]: r for r in df.sort_values("name").to_dict("records")}
    if by:
        bom = {i: product_bom(i) for i in by}
        v = df.assign(l=[bom[i][0] for i in df["id_composite"]], c=[", ".join(f"{fmt(q)} {n}" for n, q, _, _ in bom[i][1]) for i in df["id_composite"]])
        table(v.sort_values("name"), {"name": ("Product", "t"), "recipe_name": ("Beer", "t"), "l": ("Beer, L", "n1"), "c": ("Packaging", "t"), "manual_unit_price": ("List price", "n2"), "kegging_unit_cost": ("Last cost", "n2"), "price_currency": ("Currency", "t"), "status": ("Status", "t")})
    else:
        st.info("A product is what you sell: a beer in a package, such as a 20 L KeyKeg.")
    if locked("edit products"):
        return
    i = pick("Add or edit a product", [None, *by], "pro_sel", lambda x: "New product" if x is None else by[x]["name"])
    product_form(i, by.get(i, {}))


@st.fragment
def product_form(i, r):
    rec = T("recipes")
    rn = dict(zip(rec["id_recipe"], rec["name"]))
    if not rn:
        st.info("Create a recipe first.")
        return
    k = f"pf_{i}_{st.session_state.get('pro_n', 0)}"
    cur = r.get("recipe_id") if r.get("recipe_id") in rn else next((x for x, n in rn.items() if n == r.get("recipe_name")), None)
    liters, comps = product_bom(i) if i else (20.0, [])
    c = st.columns([1.4, 2, 1, 1])
    rid = c[0].selectbox("Beer", list(rn), format_func=rn.get, index=list(rn).index(cur) if cur else None, placeholder="Choose", key=f"{k}_r")
    name = c[1].text_input("Product name", r.get("name", ""), placeholder="Barke Pils, 20 L KeyKeg", key=f"{k}_n")
    lit = c[2].number_input("Beer per unit, L", min_value=0.0, value=float(liters), step=1.0, key=f"{k}_l")
    unit = c[3].text_input("Unit", r.get("output_unit") or "keg", key=f"{k}_u")
    c = st.columns([1, 1, 1, 2.4])
    price = c[0].number_input("List price", min_value=0.0, value=num(r.get("manual_unit_price")), step=10.0, key=f"{k}_p")
    ccy = c[1].text_input("Currency", r.get("price_currency") or CUR, key=f"{k}_c")
    stt = c[2].selectbox("Status", ["Active", "Inactive"], index=int(r.get("status") == "Inactive"), key=f"{k}_s")
    notes = c[3].text_input("Notes", r.get("notes", ""), key=f"{k}_o")
    h("Packaging for one unit")
    ing = Ing()
    ing.opts.sort(key=lambda x: (ing.by[x]["category"].lower() != "packaging", ing.label(x).lower()))
    kinds = {ing.key(n): t_ for n, _, _, t_ in comps}
    init = []
    for n, q, u, _ in comps:
        x = ing.key(n)
        cv = convert(q, u, ing.unit(x)) if x in ing.by else None
        init.append({"item": x, "qty": q if cv is None else cv, "unit": u})
    ls = lines(k, ing.opts, ing.label, ing.unit, init or None, what="Item")
    st.caption(f"Packaging {money(sum(x['qty'] * ing.cost(x['item']) for x in ls), 2)} per {unit or 'unit'}.")
    if st.button("Save product", type="primary", key=f"{k}_go"):
        rows = [{"component_type": kinds.get(x["item"]) or ("Packaging" if x["item"] in ing.by and ing.by[x["item"]]["category"].lower() == "packaging" else "Ingredient"),
                 "component_name": ing.by[x["item"]]["name"] if x["item"] in ing.by else x["item"][1:], "quantity": x["qty"], "unit": x["unit"]} for x in ls]
        d = {"name": name, "recipe_id": rid, "recipe_name": rn.get(rid, ""), "output_unit": unit or "unit", "manual_unit_price": price or None, "price_currency": ccy.strip() or CUR, "status": stt, "notes": notes}
        act(lambda: save_product(i, d, lit, rows), f"{name} saved.", lambda _: (clear_lines(k), st.session_state.update(pro_n=st.session_state.get("pro_n", 0) + 1)))


def fg_move():
    if locked("move stock"):
        return
    df = T("composite_products")
    by = {r["id_composite"]: r for r in df[df["status"].str.lower() != "inactive"].sort_values("name").to_dict("records")}
    if not by:
        st.info("Create a product first.")
        return
    wh = warehouses()
    mode = st.radio("What are you recording?", ["Transfer", "Count", "Opening Balance", "Adjustment IN", "Adjustment OUT"], format_func={"Transfer": "Move between warehouses", "Count": "I counted it", "Opening Balance": "Opening stock", "Adjustment IN": "Add units", "Adjustment OUT": "Remove units"}.get, horizontal=True, key="fg_m")
    c = st.columns([2, 1.4, 1.4])
    i = pick_in(c[0], "Product", by, "fg_i", lambda x: by[x]["name"])
    w = pick_in(c[1], "From" if mode == "Transfer" else "Warehouse", wh, "fg_w")
    to = pick_in(c[2], "To", [x for x in wh if x != w], "fg_to") if mode == "Transfer" else None
    g = on_hand()
    have = float(g.loc[(g["composite_id"] == i) & (g["warehouse"] == w), "units"].sum())
    st.write(f"**{plural(have, 'unit')}** in {w} now.")
    with st.form(f"fg_{mode}_{i}_{w}_{st.session_state.get('fg_n', 0)}"):
        c = st.columns([1, 1, 1, 2])
        q = c[0].number_input("Counted units" if mode == "Count" else "Units", min_value=0.0, value=max(have, 0.0) if mode == "Count" else 0.0, step=1.0)
        d = c[1].date_input("Date", today())
        cost = c[2].number_input(f"Cost per unit, {CUR}", min_value=0.0, step=1.0, help="Optional", disabled=mode not in {"Opening Balance", "Adjustment IN"})
        notes = c[3].text_input("Notes")
        go_ = st.form_submit_button("Save movement", type="primary")
    if go_:
        def save():
            if q <= 0 and mode != "Count":
                raise UserError("Enter how many units.")
            if mode == "Transfer" and not to:
                raise UserError("Add a second warehouse in Orders, Warehouses.")
            base = {"composite_id": i, "composite_name": by[i]["name"], "movement_date": d, "currency": CUR, "notes": notes}
            with tx() as t:
                t.get("composite_products", i)  # trava para a conferência valer
                hv = fg_stock(t, i, w)
                if mode in {"Transfer", "Adjustment OUT"} and q > hv + 1e-9:
                    raise UserError(f"Only {fmt(hv)} units in {w}.")
                if mode == "Transfer":
                    rows = [{**base, "warehouse": x, "quantity_units": k * u, "batch_id": bt, "reason": f"Transfer {n}"} for bt, u in take(fg_batches(i, w), q) for x, k, n in ((w, -1, "OUT"), (to, 1, "IN"))]
                elif mode == "Count":
                    if abs(q - hv) < 1e-9:
                        raise UserError("The stock already has this number.")
                    rows = [{**base, "warehouse": w, "quantity_units": q - hv, "reason": "Stock Count"}]
                else:
                    rows = [{**base, "warehouse": w, "quantity_units": -q if mode == "Adjustment OUT" else q, "reason": mode, **({"unit_cost": cost, "total_cost": cost * q} if cost else {})}]
                t.insert_many("composite_inventory", rows)
        act(save, "Stock updated.", lambda _: st.session_state.update(fg_n=st.session_state.get("fg_n", 0) + 1))


def fg_import():
    if locked("import stock"):
        return
    df, wh = T("composite_products"), warehouses()
    st.write("For opening stock of many products at once. Download the template, fill in the units and upload it.")

    @st.cache_data(show_spinner=False)
    def template(names, whs, d):
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame([{"composite_id": i, "composite_name": n, "product_unit_price": None, "product_currency": CUR, "warehouse": whs[0], "quantity_units": 0, "unit_cost": None, "currency": CUR, "movement_date": d, "reason": "Opening Balance", "notes": ""} for i, n in names] or [{"composite_id": None, "composite_name": "", "warehouse": whs[0], "quantity_units": 0}]).to_excel(w, sheet_name="FinishedGoods_Import", index=False)
            pd.DataFrame({"warehouse": whs}).to_excel(w, sheet_name="Warehouses_Lookup", index=False)
        return buf.getvalue()
    st.download_button("Download template", template(tuple(zip(df["id_composite"], df["name"])), tuple(wh), str(today())), "FinishedGoods_Import.xlsx", icon=":material/download:")
    up = st.file_uploader("Filled template", type=["xlsx"], key=f"fgi_{st.session_state.get('fgi_n', 0)}")
    if not up:
        return
    try:
        x = pd.read_excel(up, sheet_name=None, dtype=object)
        x = x.get("FinishedGoods_Import", next(iter(x.values())))
    except Exception:
        st.error("This file can't be read. Use the template.")
        return
    if not {"warehouse", "quantity_units"} <= set(x.columns):
        st.error("The file needs the columns warehouse and quantity_units.")
        return
    ids, by = dict(zip(df["id_composite"], df["name"])), {norm(n): i for i, n in zip(df["id_composite"], df["name"])}
    rows, bad, prices = [], [], {}
    for n, r in enumerate(x.to_dict("records"), 2):
        q = num(r.get("quantity_units"))
        if abs(q) < 1e-9:
            continue
        i = sid(r.get("composite_id"))
        i = i if i in ids else by.get(norm(r.get("composite_name")))
        if not i or not txt(r["warehouse"]):
            bad.append(n)
            continue
        u = num(r.get("unit_cost"))
        rows.append({"composite_id": i, "composite_name": ids[i], "warehouse": txt(r["warehouse"]), "quantity_units": q, "movement_date": as_date(r.get("movement_date"), today()), "reason": txt(r.get("reason")) or "Opening Balance", "currency": txt(r.get("currency")) or CUR, "notes": txt(r.get("notes")), **({"unit_cost": u, "total_cost": u * q} if u and q > 0 else {})})
        if num(r.get("product_unit_price")) > 0:
            prices[i] = {"manual_unit_price": num(r["product_unit_price"]), "price_currency": txt(r.get("product_currency")) or CUR}
    if bad:
        st.error(f"Rows {', '.join(map(str, bad))} have no known product or no warehouse. Fix them and upload again.")
        return
    table(pd.DataFrame(rows), {"composite_name": ("Product", "t"), "warehouse": ("Warehouse", "t"), "quantity_units": ("Units", "n0")}, empty="No row has units.")
    if rows and st.button(f"Import {plural(len(rows), 'row')}", type="primary"):
        def save():
            with tx() as t:
                t.insert_many("composite_inventory", rows)
                for i, p in prices.items():
                    t.update("composite_products", i, p)
        act(save, f"{plural(len(rows), 'row')} imported.", lambda _: st.session_state.update(fgi_n=st.session_state.get("fgi_n", 0) + 1))


# ---------- Pedidos ----------
def page_orders():
    need("sales_orders", "sales_order_items", "customers", "deposits", "composite_products", "composite_inventory")
    title("Orders")
    sec = sections("ord_sec", ["Orders", "New order", "Customers", "Warehouses"])
    {"Orders": orders_sec, "New order": new_order, "Customers": customers_sec, "Warehouses": deposits_sec}[sec]()


def orders_sec():
    o = T("sales_orders")
    if o.empty:
        st.info("No orders yet. Create one in New order.")
        return
    c = st.columns([1.2, 1.4, 1.4])
    s = pick_in(c[0], "Status", ["Open", "All", "Draft", "Confirmed", "Fulfilled", "Cancelled"], "os")
    cu = pick_in(c[1], "Customer", ["All", *sorted(x for x in o["customer_name"].unique() if x)], "oc")
    de = pick_in(c[2], "Warehouse", ["All", *sorted(x for x in o["deposit_name"].unique() if x)], "od")
    v = o[o["status"].isin(["Draft", "Confirmed"])] if s == "Open" else (o if s == "All" else o[o["status"] == s])
    if cu != "All":
        v = v[v["customer_name"] == cu]
    if de != "All":
        v = v[v["deposit_name"] == de]
    v = v.iloc[::-1].sort_values("delivery_date", ascending=s == "Open", kind="stable")
    table(v, {"order_no": ("Order", "t"), "customer_name": ("Customer", "t"), "order_date": ("Ordered", "date"), "delivery_date": ("Delivery", "date"), "deposit_name": ("Warehouse", "t"), "status": ("Status", "t"), "total": ("Total", "n2"), "currency": ("Currency", "t")}, empty="No orders with these filters.")
    if v.empty:
        return
    by = {r["id_sales_order"]: r for r in v.to_dict("records")}
    i = pick("Open order", by, "order_sel", lambda x: f"{by[x]['order_no'] or '#' + x}, {by[x]['customer_name']}, {by[x]['status'].lower()}")
    r = by[i]
    h(r["order_no"] or f"Order #{i}")
    st.write(f"**{r['customer_name']}**, delivery {day(r['delivery_date'])} from {r['deposit_name']}. Status: **{r['status']}**" + (f" on {day(r['fulfilled_date'])}" if r["status"] == "Fulfilled" else "") + ".")
    ls, g = order_lines(i), on_hand()
    g = g[g["warehouse"] == r["deposit_name"]].set_index("composite_id")["units"]
    spec = {"product_name": ("Product", "t"), "quantity": ("Qty", "n0"), "unit": ("Unit", "t"), "unit_price": ("Price", "n2"), "line_total": (f"Total, {r['currency'] or CUR}", "n2")}
    if r["status"] in {"Draft", "Confirmed"}:
        ls = ls.assign(have=lookup(ls["product_id"], g))
        spec["have"] = ("In stock there", "n0")
    table(ls, spec, empty="This order has no items.")
    st.write(f"Total **{money(r['total'], 2, r['currency'])}**")
    if r["notes"]:
        st.caption(r["notes"])
    with st.container(horizontal=True):
        if can_write():
            if r["status"] == "Draft" and st.button("Confirm order", key=f"oc_{i}", type="primary"):
                act(lambda: set_order(r, "confirm"), f"{r['order_no']} confirmed.")
            if r["status"] in {"Draft", "Confirmed"} and confirm("Deliver", f"Take the items out of {r['deposit_name']} and mark the order as fulfilled?", f"of_{i}", "Deliver and update stock", icon=":material/local_shipping:", type="primary" if r["status"] == "Confirmed" else "secondary"):
                act(lambda: set_order(r, "fulfill"), f"{r['order_no']} delivered. Stock updated.")
            if r["status"] != "Cancelled" and confirm("Cancel order", "The items go back to stock." if r["status"] == "Fulfilled" else "The order stays in the list as cancelled.", f"ox_{i}", "Cancel it"):
                act(lambda: set_order(r, "cancel"), f"{r['order_no']} cancelled.")
        k = f"opdf_{i}_{r['status']}"
        if st.button("Prepare confirmation", key=f"mk_{k}", icon=":material/picture_as_pdf:"):
            st.session_state[k] = order_pdf(r)
        if k in st.session_state:
            st.download_button("Download PDF", st.session_state[k], f"order_{r['order_no'] or i}.pdf", "application/pdf", key=f"dl_{k}")


@st.fragment
def new_order():
    if locked("create an order"):
        return
    cu, de, pr = T("customers"), T("deposits"), T("composite_products")
    cu, de = cu[cu["status"].str.lower() != "inactive"], de[de["status"].str.lower() != "inactive"]
    pr = pr[pr["status"].str.lower() != "inactive"]
    miss = [n for n, d in (("a customer in Customers", cu), ("a warehouse in Warehouses", de), ("a product in Products", pr)) if d.empty]
    if miss:
        st.info("Before the first order, add " + ", ".join(miss) + ".")
        return
    C, D = {r["id_customer"]: r for r in cu.sort_values("name").to_dict("records")}, {r["id_deposit"]: r for r in de.to_dict("records")}
    by = {r["id_composite"]: r for r in pr.sort_values("name").to_dict("records")}
    n = st.session_state.get("so_n", 0)
    c = st.columns([2, 1.6, 1.1, 1.1, 0.9])
    ci = c[0].selectbox("Customer", list(C), format_func=lambda x: C[x]["name"], index=None, placeholder="Choose", key=f"so_c_{n}")
    di = c[1].selectbox("Warehouse", list(D), format_func=lambda x: D[x]["name"], key=f"so_d_{n}")
    d0 = c[2].date_input("Order date", today(), key=f"so_o_{n}")
    d1 = c[3].date_input("Delivery", today() + timedelta(days=1), key=f"so_v_{n}")
    ccy = c[4].selectbox("Currency", list(dict.fromkeys([CUR, "NOK", "SEK", "DKK", "EUR", "USD"])), key=f"so_y_{n}")
    g = on_hand()
    g = g[g["warehouse"] == D[di]["name"]].set_index("composite_id")["units"]
    op = T("sales_orders")
    op = op[op["status"].isin(["Draft", "Confirmed"]) & (op["deposit_name"] == D[di]["name"])]["id_sales_order"]
    it = T("sales_order_items")
    res = it[it["sales_order_id"].isin(op)].groupby("product_id")["quantity"].sum()

    def hint(i, q):
        a, r = float(g.get(i, 0)), float(res.get(i, 0))
        return f"{fmt(a)} in stock" + (f", {fmt(r)} already promised." if r else "."), q > a - r + 1e-9
    ls = lines(f"so_{n}", list(by), lambda i: by[i]["name"] if i in by else i, lambda i: by[i]["output_unit"] if i in by else "", price=lambda i: price_of(by[i]), hint=hint, what="Product", add="Add product", price_label=f"Price, {ccy}")
    notes = st.text_input("Notes", key=f"so_t_{n}")
    st.write(f"Total **{money(sum(x['qty'] * x['price'] for x in ls), 2, ccy)}**")
    if st.button("Create order", type="primary", key="so_go"):
        act(lambda: create_order(C.get(ci), D.get(di), d0, d1, ccy, notes, [{**x, "id": x["item"], "name": by[x["item"]]["name"]} for x in ls]), lambda no: f"Order {no} created as draft.",
            lambda _: (clear_lines(f"so_{n}"), st.session_state.update(so_n=n + 1, _goto_ord="Orders")))


def customer_fields(r, k):
    c = st.columns(3)
    d = {"name": c[0].text_input("Name", r.get("name", ""), key=f"{k}_n"), "org_no": c[1].text_input("Org. number", r.get("org_no", ""), key=f"{k}_o"), "status": c[2].selectbox("Status", ["Active", "Inactive"], index=int(r.get("status") == "Inactive"), key=f"{k}_s"),
         "email": c[0].text_input("Email", r.get("email", ""), key=f"{k}_e"), "phone": c[1].text_input("Phone", r.get("phone", ""), key=f"{k}_p")}
    c = st.columns(3)
    d.update(delivery_address=c[0].text_area("Delivery address", r.get("delivery_address", ""), key=f"{k}_d", height=90), billing_address=c[1].text_area("Billing address", r.get("billing_address", ""), key=f"{k}_b", height=90), notes=c[2].text_area("Notes", r.get("notes", ""), key=f"{k}_t", height=90))
    return d


def customers_sec():
    df, o = T("customers"), T("sales_orders")
    ok = o[o["status"] == "Fulfilled"]
    last = o.groupby("customer_id")["order_date"].max().to_dict()
    v = df.assign(rev=lookup(df["id_customer"], ok.groupby("customer_id")["total"].sum()), last=pd.to_datetime(pd.Series([last.get(i) for i in df["id_customer"]], index=df.index, dtype=object)))
    table(v.sort_values("rev", ascending=False), {"name": ("Customer", "t"), "email": ("Email", "t"), "phone": ("Phone", "t"), "rev": ("Delivered, total", "n0"), "last": ("Last order", "date"), "status": ("Status", "t")}, empty="No customers yet.")
    record_editor("customers", df, "customer", customer_fields, ("sales_orders.customer_name",), lambda r: (o["customer_id"] == r["id_customer"]).any(), "It has orders. Set it to Inactive instead")


def deposit_fields(r, k):
    c = st.columns(4)
    d = {"name": c[0].text_input("Name", r.get("name", ""), key=f"{k}_n"), "city": c[1].text_input("City", r.get("city", ""), key=f"{k}_c"), "country": c[2].text_input("Country", r.get("country", "") or "Norway", key=f"{k}_y"), "status": c[3].selectbox("Status", ["Active", "Inactive"], index=int(r.get("status") == "Inactive"), key=f"{k}_s")}
    c = st.columns(2)
    d.update(address=c[0].text_input("Address", r.get("address", ""), key=f"{k}_a"), notes=c[1].text_input("Notes", r.get("notes", ""), key=f"{k}_t"))
    return d


def deposits_sec():
    df, g = T("deposits"), on_hand()
    table(df.assign(u=lookup(df["name"], g.groupby("warehouse")["units"].sum())), {"name": ("Warehouse", "t"), "address": ("Address", "t"), "city": ("City", "t"), "u": ("Units in stock", "n0"), "status": ("Status", "t")}, empty="No warehouses yet.")
    record_editor("deposits", df, "warehouse", deposit_fields, ("composite_inventory.warehouse", "sales_orders.deposit_name", "production_keg_runs.warehouse"),
                  lambda r: (T("composite_inventory")["warehouse"] == r["name"]).any() or (T("sales_orders")["deposit_id"] == r["id_deposit"]).any(), "It has stock or orders. Set it to Inactive instead")


# ---------- Calendário ----------
def page_calendar():
    need("calendar_events", "tasks", "equipment", "production_batches", "breweries")
    title("Calendar")
    sec = sections("cal_sec", ["Month", "Events", "Tasks", "Cleaning and service"])
    {"Month": cal_month, "Events": cal_events, "Tasks": cal_tasks, "Cleaning and service": cal_care}[sec]()


def cal_month():
    m = st.session_state.setdefault("cal_m", today().replace(day=1))

    def move(n):
        if n == 0:
            st.session_state["cal_m"] = today().replace(day=1)
        else:
            k = m.year * 12 + m.month - 1 + n
            st.session_state["cal_m"] = date(k // 12, k % 12 + 1, 1)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Previous month", icon=":material/chevron_left:", on_click=move, args=(-1,))
        st.button("Today", on_click=move, args=(0,))
        st.button("Next month", icon=":material/chevron_right:", on_click=move, args=(1,))
        st.subheader(f"{m:%B %Y}", anchor=False)
    weeks = calendar.Calendar(0).monthdatescalendar(m.year, m.month)
    it, used = {}, {}
    for d, k, n, x, i in agenda_items(weeks[0][0], weeks[-1][-1]):
        it.setdefault(d, []).append((k, n, x, i == "done"))
        used[k if k in EVENT_COLORS else "Other"] = 1
    out = "".join(f"<div class='dow'>{d}</div>" for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    for w in weeks:
        for d in w:
            ev = "".join(f"<div class='ev{' done' if dn else ''}' style='background:{EVENT_COLORS.get(k, EVENT_COLORS['Other'])}' title='{esc(k)}: {esc(n)}{' / ' + esc(x) if x else ''}'>{esc(n)}</div>" for k, n, x, dn in it.get(d, []))
            out += f"<div class='day{' off' if d.month != m.month else ''}{' now' if d == today() else ''}'><span class='n'>{d.day}</span>{ev}</div>"
    st.markdown(f"<div class='cal'>{out}</div>" + (f"<div class='key'>{''.join(f'<span><i style=background:{EVENT_COLORS[k]}></i>{k}</span>' for k in used)}</div>" if used else ""), unsafe_allow_html=True)


def occurrences(d, rep, until):
    out, i = [d], 1
    while rep != "Never" and len(out) < 400:
        x = d + timedelta(days=i) if rep == "Daily" else d + timedelta(weeks=i) if rep == "Weekly" else (pd.Timestamp(d) + pd.DateOffset(months=i)).date()
        if x > until:
            break
        out.append(x)
        i += 1
    return out


def cal_events():
    df = T("calendar_events")
    c = st.columns([1.2, 2])
    past = c[0].toggle("Show past events", key="ev_past")
    v = df if past else df[df["end_date"].fillna(df["start_date"]) >= pd.Timestamp(today())]
    table(v.sort_values("start_date", ascending=not past), {"start_date": ("Date", "date"), "title": ("Event", "t"), "event_type": ("Type", "t"), "equipment": ("Equipment", "t"), "notes": ("Notes", "t")}, empty="No upcoming events.")
    if not locked("add or edit events"):
        event_form(v)


@st.fragment
def event_form(v):
    by = {r["id_event"]: r for r in v.sort_values("start_date").to_dict("records")}
    i = pick("Add or edit an event", [None, *by], "ev_sel", lambda x: "New event" if x is None else f"{day(by[x]['start_date'])}, {by[x]['title']}")
    r, k = by.get(i, {}), f"ev_{i}_{st.session_state.get('ev_n', 0)}"
    types = list(dict.fromkeys([*EVENT_TYPES, *([r["event_type"]] if r.get("event_type") else [])]))
    c = st.columns([2, 1.2, 1])
    ti = c[0].text_input("Title", r.get("title", ""), key=f"{k}_t")
    ty = c[1].selectbox("Type", types, index=types.index(r["event_type"]) if r.get("event_type") else 0, key=f"{k}_y")
    d = c[2].date_input("Date", as_date(r.get("start_date"), today()), key=f"{k}_d")
    c = st.columns([2, 1.2, 1])
    eq = T("equipment")["name"].tolist()
    cur = [x.strip() for x in txt(r.get("equipment")).split(",") if x.strip()]
    e = c[0].multiselect("Equipment", list(dict.fromkeys([*eq, *cur])), cur, key=f"{k}_e")
    rep, until = "Never", d
    if not i:
        rep = c[1].selectbox("Repeat", ["Never", "Daily", "Weekly", "Monthly"], key=f"{k}_r")
        if rep != "Never":
            until = c[2].date_input("Until", d + timedelta(days={"Daily": 14, "Weekly": 84, "Monthly": 183}[rep]), key=f"{k}_u_{rep}")
    notes = st.text_area("Notes", r.get("notes", ""), key=f"{k}_n", height=70)
    days = occurrences(d, rep, until)
    with st.container(horizontal=True):
        if st.button("Save event" if i or len(days) == 1 else f"Add {len(days)} events", type="primary", key=f"{k}_go"):
            def save():
                if not ti.strip():
                    raise UserError("Give the event a title.")
                base = {"title": ti.strip(), "event_type": ty, "equipment": ", ".join(e), "notes": notes}
                with tx() as t:
                    if i:
                        span = (as_date(r["end_date"], as_date(r["start_date"])) - as_date(r["start_date"])) if as_date(r["start_date"]) else timedelta(0)
                        t.update("calendar_events", i, {**base, "start_date": d, "end_date": d + span})
                        if r["event_type"] == "Production" and r["batch_id"] in set(T("production_batches")["id_batch"]):
                            t.update("production_batches", r["batch_id"], {"planned_date": d})
                    else:
                        t.insert_many("calendar_events", [{**base, "start_date": x, "end_date": x, "batch_id": "", "created_by": t.user} for x in days])
            act(save, f"{ti} saved.", lambda _: st.session_state.update(ev_n=st.session_state.get("ev_n", 0) + 1))
        if i and confirm("Delete event", f"Delete {r['title']}?", f"{k}_x", "Delete", icon=":material/delete:"):
            def rm():
                with tx() as t:
                    t.delete("calendar_events", i)
            act(rm, "Event deleted.")


def cal_tasks():
    df = T("tasks")
    done = st.toggle("Show finished tasks", key="tk_done")
    v = df if done else df[df["status"] != "Done"]
    rank = {"High": 0, "Medium": 1, "Low": 2}
    v = v.assign(p=v["priority"].map(rank)).sort_values(["due_date", "p"])
    if v.empty:
        st.caption("No open tasks.")
    for r in v.to_dict("records"):
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            d = as_date(r["due_date"])
            late = d and d < today() and r["status"] != "Done"
            st.markdown(f"**{r['title']}**" + (f", {r['equipment']}" if r["equipment"] else "") + f"  \n{':red[Late since ' + day(d) + ']' if late else 'Due ' + day(d)}. {r['priority']} priority. {r['description']}", width="stretch")
            if can_write():
                if r["status"] != "Done" and st.button("Done", key=f"tk_{r['id_task']}", icon=":material/check:"):
                    def go_(i=r["id_task"]):
                        with tx() as t:
                            t.update("tasks", i, {"status": "Done", "done_date": today()})
                    act(go_, f"{r['title']} done.")
                if st.button("Delete", key=f"tkx_{r['id_task']}", type="tertiary"):
                    def rm(i=r["id_task"]):
                        with tx() as t:
                            t.delete("tasks", i)
                    act(rm, "Task deleted.")
    if locked("add a task"):
        return
    with st.form(f"tk_new_{st.session_state.get('tk_n', 0)}"):
        h("New task")
        c = st.columns([2, 1.2, 1.4, 1, 1])
        ti = c[0].text_input("Task")
        ty = c[1].selectbox("Type", ["Cleaning", "Maintenance", "Quality Check", "Inventory", "Other"])
        e = c[2].selectbox("Equipment", T("equipment")["name"].tolist(), index=None, placeholder="None")
        d = c[3].date_input("Due", today() + timedelta(days=1))
        p = c[4].selectbox("Priority", ["High", "Medium", "Low"], index=1)
        desc = st.text_input("Description")
        go2 = st.form_submit_button("Add task", type="primary")
    if go2:
        def save():
            if not ti.strip():
                raise UserError("Write what needs to be done.")
            with tx() as t:
                t.insert("tasks", {"title": ti.strip(), "task_type": ty, "equipment": e or "", "due_date": d, "priority": p, "description": desc, "status": "Open", "created_by": t.user})
        act(save, "Task added.", lambda _: st.session_state.update(tk_n=st.session_state.get("tk_n", 0) + 1))


CLEAN_DAYS = {"Daily": 1, "Weekly": 7, "Monthly": 30}


def cal_care():
    eq = T("equipment")
    if eq.empty:
        st.info("Add equipment first.")
        return
    occ = holding()

    def rows(col, limit, verb, fn, empty):
        v = eq[eq[col].notna() & (eq[col] <= pd.Timestamp(today() + timedelta(days=limit)))].sort_values(col)
        if v.empty:
            st.caption(empty)
        for r in v.to_dict("records"):
            d = as_date(r[col])
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{r['name']}**, {r['type']}  \n" + (f":red[{plural((today() - d).days, 'day')} late]" if d < today() else "Today" if d == today() else f"{d:%a %d %b}") + (". In use now." if r["name"] in occ else ""), width="stretch")
                if can_write() and st.button(verb, key=f"{col}_{r['id_equipment']}", icon=":material/check:"):
                    act(lambda r=r: fn(r), f"{r['name']}: {verb.lower()}.")
    a, b = st.columns(2, gap="large")
    with a:
        h("Cleaning")
        st.caption("A tank enters this list when a batch leaves it.")

        def clean(r):
            n = CLEAN_DAYS.get(r["cleaning_frequency"])
            with tx() as t:
                t.update("equipment", r["id_equipment"], {"cleaning_due": today() + timedelta(days=n) if n else None, **({"status": "Ready"} if r["status"] == "Cleaning" else {})})
        rows("cleaning_due", 7, "Cleaned", clean, "Nothing to clean this week.")
    with b:
        h("Service")
        st.caption("Marking as serviced schedules the next one in 90 days.")

        def serv(r):
            with tx() as t:
                t.update("equipment", r["id_equipment"], {"next_maintenance": today() + timedelta(days=90)})
        rows("next_maintenance", 30, "Serviced", serv, "No service due in 30 days.")


# ---------- Equipamentos ----------
EQ_TYPES = ["Fermentation Tank", "Bright Beer Tank (BBT)", "Serving Tank", "Brew Kettle", "Mash Tun", "Whirlpool", "Heat Exchanger", "Hot Liquor Tank (HLT)", "Cold Liquor Tank (CLT)", "Glycol Unit", "Pump", "Chiller", "Compressor", "Keg Washer", "Can Filler", "Bottling Line", "Labeler", "Filter", "Centrifuge", "Carbonation Stone", "Yeast Brink", "CIP System", "Other"]
EQ_STATUS = ["Empty", "Ready", "Cleaning", "Operational", "Standby", "Maintenance", "Out of Service"]
BR_TYPES = ["Production Brewery", "Pilot System", "Taproom Brewery", "Contract Brewery", "Experimental", "Other"]


def page_equipment():
    need("equipment", "breweries", "production_batches", "recipes", "production_events", "serving_tanks")
    title("Equipment")
    sec = sections("eq_sec", ["Tanks", "Equipment", "Breweries"])
    if sec == "Tanks":
        tank_board()
        occ = holding()
        if occ and can_write():
            with st.expander("Release a tank by hand"):
                st.write("Use this only if a batch is shown in a tank it already left. To move beer, use Transfer in Production.")
                v = pick("Tank", occ, "rel_v", lambda x: f"{x}, {occ[x]['label']}")
                if confirm("Release tank", f"Take {occ[v]['label']} out of {v}? An active batch stays active, without a tank. A serving tank counts as empty.", "rel_x", "Release"):
                    def go_():
                        if not occ[v]["active"] or occ[v].get("fill"):
                            return empty_serving(occ[v], v, 0, today())
                        with tx() as t:
                            t.update("production_batches", occ[v]["id_batch"], {"current_vessel": ""})
                            vacate(t, v, today())
                    act(go_, f"{v} released.")
    elif sec == "Equipment":
        equipment_sec()
    else:
        breweries_sec()


def equipment_sec():
    eq, br = T("equipment"), T("breweries")
    bn, occ = dict(zip(br["id_brewery"], br["name"])), holding()
    c = st.columns([1.4, 1.4, 2])
    ty = pick_in(c[0], "Type", ["All", *sorted(x for x in eq["type"].unique() if x)], "eq_t")
    bb = pick_in(c[1], "Brewery", ["All", *bn], "eq_b", lambda x: bn.get(x, x))
    v = eq if ty == "All" else eq[eq["type"] == ty]
    v = v if bb == "All" else v[v["brewery_id"] == bb]
    v = v.assign(b=v["brewery_id"].map(bn), s=["In Use" if n in occ else ("Empty" if s == "In Use" else s) for n, s in zip(v["name"], v["status"])])
    table(v, {"name": ("Name", "t"), "type": ("Type", "t"), "capacity_liters": ("Capacity, L", "n0"), "s": ("Status", "t"), "b": ("Brewery", "t"), "manufacturer": ("Manufacturer", "t"), "cleaning_due": ("Cleaning due", "date"), "next_maintenance": ("Service due", "date")}, empty="No equipment yet.")
    if locked("edit equipment"):
        return
    if not bn:
        st.info("Add a brewery first, in Breweries.")
        return
    by = {r["id_equipment"]: r for r in v.to_dict("records")}
    i = pick("Add or edit equipment", [None, *by], "eq_sel", lambda x: "New equipment" if x is None else by[x]["name"])
    r, n = by.get(i, {}), st.session_state.get("eq_n", 0)
    types = list(dict.fromkeys([*EQ_TYPES, *([r["type"]] if r.get("type") else [])]))
    stats = list(dict.fromkeys([*EQ_STATUS, *([r["status"]] if r.get("status") and r["status"] != "In Use" else [])]))
    with st.form(f"eq_{i}_{n}"):
        c = st.columns(4)
        d = {"name": c[0].text_input("Name", r.get("name", "")), "type": c[1].selectbox("Type", types, index=types.index(r["type"]) if r.get("type") else 0), "capacity_liters": c[2].number_input("Capacity, L", min_value=0.0, value=num(r.get("capacity_liters"), 1000.0), step=10.0),
             "brewery_id": c[3].selectbox("Brewery", list(bn), format_func=bn.get, index=list(bn).index(r["brewery_id"]) if r.get("brewery_id") in bn else 0)}
        c = st.columns(4)
        s = c[0].selectbox("Status", stats, index=stats.index(r["status"]) if r.get("status") in stats else 0, help="In Use is set by the batch in the tank")
        d.update(manufacturer=c[1].text_input("Manufacturer", r.get("manufacturer", "")), model=c[2].text_input("Model", r.get("model", "")), serial_number=c[3].text_input("Serial number", r.get("serial_number", "")))
        c = st.columns(4)
        fq = ["After each use", "Daily", "Weekly", "Monthly", "As needed"]
        d.update(material=c[0].text_input("Material", r.get("material", "") or "Stainless Steel"), cleaning_frequency=c[1].selectbox("Cleaning", fq, index=fq.index(r["cleaning_frequency"]) if r.get("cleaning_frequency") in fq else 0),
                 install_date=c[2].date_input("Installed", as_date(r.get("install_date"))), next_maintenance=c[3].date_input("Next service", as_date(r.get("next_maintenance"))))
        c = st.columns([1, 1, 1, 1])
        d.update(pressure_rating=c[0].number_input("Pressure rating, psi", min_value=0.0, value=num(r.get("pressure_rating"), None), step=0.5), has_jacket=int(c[1].checkbox("Cooling jacket", num(r.get("has_jacket")) > 0)), has_sight_glass=int(c[2].checkbox("Sight glass", num(r.get("has_sight_glass")) > 0)),
                 notes=st.text_area("Notes", r.get("notes", ""), height=70))
        go_ = st.form_submit_button("Save equipment", type="primary")
    if go_:
        if not (r.get("name") in occ):
            d["status"] = s
        act(lambda: save_named("equipment", i, d, ("production_batches.current_vessel", "production_batches.planned_vessel", "serving_tanks.vessel")), f"{d['name']} saved.", lambda _: st.session_state.update(eq_n=n + 1))
    if i:
        with st.container(horizontal=True):
            if st.button("Duplicate", icon=":material/content_copy:", key=f"eqd_{i}"):
                base, k = r["name"], 2
                while (eq["name"] == f"{base} ({k})").any():
                    k += 1
                act(lambda: save_named("equipment", None, {**{x: r[x] for x in COLS["equipment"] if x in r and x not in {"created_date", "serial_number", "cleaning_due"}}, "name": f"{base} ({k})", "status": "Empty"}), f"{base} ({k}) created.")
            u = r["name"] in occ
            if confirm("Delete equipment", f"Delete {r['name']}?", f"eqx_{i}", "Delete", icon=":material/delete:", disabled=u, help="A batch is in this tank" if u else None):
                def rm():
                    with tx() as t:
                        t.delete("equipment", i)
                act(rm, f"{r['name']} deleted.")


def brewery_fields(r, k):
    c = st.columns(3)
    types = list(dict.fromkeys([*BR_TYPES, *([r["type"]] if r.get("type") else [])]))
    sts = ["Active", "Inactive", "Under Construction", "Maintenance"]
    t = lambda col, lab, f, dv="": col.text_input(lab, r.get(f, "") or dv, key=f"{k}_{f}")  # noqa: E731
    d = {"name": t(c[0], "Name", "name"), "type": c[1].selectbox("Type", types, index=types.index(r["type"]) if r.get("type") else 0, key=f"{k}_ty"), "status": c[2].selectbox("Status", sts, index=sts.index(r["status"]) if r.get("status") in sts else 0, key=f"{k}_st"),
         "address": t(c[0], "Address", "address"), "city": t(c[1], "City", "city"), "country": t(c[2], "Country", "country", "Norway"), "postal_code": t(c[0], "Postal code", "postal_code"), "state": t(c[1], "State or region", "state"), "license_number": t(c[2], "License number", "license_number"),
         "contact_person": t(c[0], "Contact", "contact_person"), "contact_phone": t(c[1], "Phone", "contact_phone"), "contact_email": t(c[2], "Email", "contact_email"),
         "default_batch_size": c[0].number_input("Usual batch, L", min_value=0.0, value=num(r.get("default_batch_size"), 1000.0), step=50.0, key=f"{k}_bs"), "annual_capacity_hl": c[1].number_input("Yearly capacity, hL", min_value=0.0, value=num(r.get("annual_capacity_hl")), step=10.0, key=f"{k}_ac"),
         "established_date": c[2].date_input("Established", as_date(r.get("established_date")), min_value=date(1800, 1, 1), key=f"{k}_ed"), "has_lab": int(st.checkbox("Has a quality lab", num(r.get("has_lab")) > 0, key=f"{k}_lb"))}
    d["description"] = st.text_area("Description", r.get("description", ""), key=f"{k}_ds", height=70)
    return d


def breweries_sec():
    br, eq = T("breweries"), T("equipment")
    tk = tanks()
    v = br.assign(n=lookup(br["id_brewery"], eq.groupby("brewery_id").size()), t=lookup(br["id_brewery"], tk.groupby("brewery_id")["capacity_liters"].sum()))
    table(v, {"name": ("Brewery", "t"), "type": ("Type", "t"), "city": ("City", "t"), "default_batch_size": ("Usual batch, L", "n0"), "t": ("Tank capacity, L", "n0"), "n": ("Equipment", "n0"), "annual_capacity_hl": ("Yearly capacity, hL", "n0"), "status": ("Status", "t")}, empty="No breweries yet.")
    record_editor("breweries", br, "brewery", brewery_fields, ("recipes.brewery_name",), lambda r: (eq["brewery_id"] == r["id_brewery"]).any(), "It still has equipment. Move or delete the equipment first")


# ---------- Análises ----------
def page_analytics():
    need("production_batches", "production_events", "production_consumptions", "production_keg_runs", "purchase_orders", "purchase_order_items", "purchases", "ingredients", "stock_movements", "sales_orders", "sales_order_items", "composite_products", "composite_product_items", "composite_inventory", "recipes", "recipe_items", "serving_tanks")
    title("Analytics")
    c = st.columns([3, 1], vertical_alignment="bottom")
    with c[0]:
        sec = sections("an_sec", ["Overview", "Margins", "Production", "Sales", "Stock flow", "Report builder"])
    d0, d1 = period(c[1], "an_p")
    {"Overview": an_overview, "Margins": an_margins, "Production": an_production, "Sales": an_sales, "Stock flow": an_flow, "Report builder": an_builder}[sec](d0, d1)


def real_orders(d0, d1):
    o = between(T("sales_orders"), "order_date", d0, d1)
    return o[~o["status"].str.lower().isin(["draft", "cancelled", "canceled"])]


def brewed(d0, d1):
    """Lotes brassados no período, pela data do brew."""
    b = batches()
    ev = T("production_events")
    ev = ev[ev["event_type"].str.lower() == "brew"].drop_duplicates("batch_id", keep="last").set_index("batch_id")["event_date"]
    b = b[b["brewed_volume_l"].fillna(0) > 0]
    b = b.assign(brew=pd.to_datetime(pd.Series([ev.get(i) for i in b["id_batch"]], index=b.index, dtype=object)).fillna(b["planned_date"]), cost=lookup(b["id_batch"], T("production_consumptions").groupby("batch_id")["total_cost"].sum()))
    return between(b, "brew", d0, d1)


def an_overview(d0, d1):
    o, p, b = real_orders(d0, d1), between(purchases_flat(), "date", d0, d1), brewed(d0, d1)
    c = st.columns(4)
    c[0].metric("Sales", money(o["total"].sum()), help="Confirmed and delivered orders")
    c[1].metric("Purchases", money(p["spend"].sum()), help="Net of returns")
    c[2].metric("Beer brewed", f"{fmt(b['brewed_volume_l'].sum() / 100, 1)} hL")
    c[3].metric("Ingredient stock", money(ingredients()["value"].sum()), help="Value today")
    h(f"Sales and purchases by month, {CUR}")
    x = pd.concat([pd.DataFrame({"d": o["order_date"], "s": o["total"], "p": 0.0}), pd.DataFrame({"d": p["date"], "s": 0.0, "p": p["spend"]})])
    month_bars(x[x["d"].notna()], "d", {"s": "Sales", "p": "Purchases"}, "an_ov", CUR, 340)
    st.caption("Both series use the same scale.")


def an_production(d0, d1):
    b = brewed(d0, d1)
    if b.empty:
        st.info("No brew in this period.")
        return
    vol = b["brewed_volume_l"].sum()
    done = b[b["status"].str.lower() == "completed"]
    days = (done["finished_date"] - done["brew"].dt.normalize()).dt.days
    c = st.columns(4)
    c[0].metric("Batches", len(b))
    c[1].metric("Brewed", f"{fmt(vol / 100, 1)} hL")
    c[2].metric("Losses", f"{done['loss_l'].sum() / done['brewed_volume_l'].sum() * 100:.1f} %" if len(done) else "Unknown", help="Share of the volume brewed in finished batches")
    c[3].metric("Brew to finish", f"{days.median():.0f} days" if days.notna().any() else "Unknown", help="Median of finished batches")
    h("Liters brewed by month")
    month_bars(b, "brew", {"brewed_volume_l": "Brewed"}, "an_pm", "L")
    g = b.groupby("recipe_name").agg(n=("id_batch", "count"), l=("brewed_volume_l", "sum"), e=("efficiency", "mean"), c=("cost", "sum")).sort_values("l", ascending=False)
    x, y = st.columns(2, gap="large")
    with x:
        h("Liters by beer")
        hbar(g.head(12).index, g.head(12)["l"], "an_pr", "L")
    with y:
        h("By beer")
        table(g.assign(cpl=g["c"] / g["l"]).reset_index(), {"recipe_name": ("Beer", "t"), "n": ("Batches", "n0"), "l": ("Liters", "n0"), "e": ("Efficiency, %", "n1"), "cpl": (f"Materials, {CUR} per L", "n2")})
    h("Batch by batch, against the recipe")
    rec = T("recipes").set_index("id_recipe")
    rows = []
    for r in b.sort_values("brew", ascending=False).to_dict("records"):
        t_ = rec.loc[r["recipe_id"]] if r["recipe_id"] in rec.index else {}
        br, keg, sv, loss, left, gap = mass_balance(r)
        g_ = readings(r["id_batch"])["gravity"].dropna()
        rows.append({"d": r["brew"], "b": r["label"], "og": r["og"], "og0": t_.get("og"), "fg": g_.iloc[-1] if len(g_) else None, "fg0": t_.get("fg"), "e": r["efficiency"], "e0": t_.get("efficiency"), "v": br, "k": keg, "s": sv, "y": (keg + sv) / br * 100 if keg + sv and r["status"].lower() == "completed" else None, "g": gap, "c": r["cost"] / br if br else None})
    v_ = pd.DataFrame(rows)
    table(v_, {"d": ("Brewed", "date"), "b": ("Batch", "t"), "og": ("OG, °P", "n1"), "og0": ("Recipe OG", "n1"), "fg": ("Last °P", "n1"), "fg0": ("Recipe FG", "n1"), "e": ("Efficiency, %", "n0"), "e0": ("Recipe eff.", "n0"), "v": ("Brewed, L", "n0"), "k": ("Packaged, L", "n0"), "s": ("Serving, L", "n0"), "y": ("Yield, %", "n0"), "g": ("Unexplained, L", "n0"), "c": (f"{CUR} per L", "n2")})
    st.caption("Yield is packaged plus serving over brewed, for finished batches. Unexplained is beer that was neither packaged, served, lost nor still in the tank.")
    csv_button(v_, "batches.csv", "an_bb")


def an_sales(d0, d1):
    o = real_orders(d0, d1)
    if o.empty:
        st.info("No confirmed or delivered order in this period.")
        return
    f = o[o["fulfilled_date"].notna() & o["delivery_date"].notna()]
    late = (f["fulfilled_date"] - f["delivery_date"]).dt.days
    c = st.columns(4)
    c[0].metric("Sales", money(o["total"].sum()))
    c[1].metric("Orders", len(o))
    c[2].metric("Average order", money(o["total"].mean()))
    c[3].metric("On time", f"{(late <= 0).mean() * 100:.0f} %" if len(f) else "Unknown", help=f"{len(f)} delivered orders. Worst delay {max(late.max(), 0)} days" if len(f) else None)
    if o["currency"].nunique() > 1:
        st.warning("These orders use different currencies, and the totals add them without converting.")
    h(f"Sales by month, {CUR}")
    month_bars(o, "order_date", {"total": "Sales"}, "an_sm", CUR)
    a, b = st.columns(2, gap="large")
    with a:
        h(f"Customers, {CUR}")
        g = o.groupby("customer_name")["total"].sum().nlargest(12)
        hbar(g.index, g, "an_sc", CUR)
    with b:
        h(f"Products, {CUR}")
        it = T("sales_order_items")
        g = it[it["sales_order_id"].isin(o["id_sales_order"])].groupby("product_name")["line_total"].sum().nlargest(12)
        hbar(g.index, g, "an_sp", CUR)


def an_flow(d0, d1):
    mv = between(T("stock_movements"), "movement_date", d0, d1)
    if mv.empty:
        st.info("No stock movement in this period.")
        return
    cost = {k: r for k, r in ing_index().items()}
    mv = mv.assign(v=[num(q) * cost[norm(n)]["cost"] if norm(n) in cost else 0.0 for q, n in zip(mv["delta_qty"], mv["ingredient_name"])])
    st.write("Valued at today's cost, so kilos, grams and units can be compared.")
    x = mv.assign(i=mv["v"].clip(lower=0), o=-mv["v"].clip(upper=0))
    h(f"In and out by month, {CUR}")
    month_bars(x, "movement_date", {"i": "In", "o": "Out"}, "an_fm", CUR)
    a, b = st.columns(2, gap="large")
    with a:
        h(f"Why it moved, {CUR}")
        g = x.assign(a=x["v"].abs()).groupby("reason")["a"].sum().nlargest(10)
        hbar(g.index, g, "an_fr", CUR)
    with b:
        h(f"Most used, {CUR}")
        g = x[x["reason"].isin(["Brew", "Dry Hop", "Add Adjunct", "Kegging"])].groupby("ingredient_name")["o"].sum().nlargest(10)
        hbar(g.index, g, "an_fu", CUR)


def an_builder(d0, d1):
    sets = {"Purchases": purchases_flat, "Batches": batches, "Materials used": lambda: T("production_consumptions"), "Kegging": lambda: T("production_keg_runs"), "Stock movements": lambda: T("stock_movements"), "Orders": lambda: T("sales_orders"),
            "Order items": lambda: T("sales_order_items").merge(T("sales_orders")[["id_sales_order", "order_date", "customer_name", "status"]], left_on="sales_order_id", right_on="id_sales_order", how="left"), "Packaged stock": lambda: T("composite_inventory"), "Ingredients": ingredients}
    c = st.columns(5)
    ds = c[0].selectbox("Data", list(sets), key="rb_d")
    df = sets[ds]()
    if df.empty:
        st.info("This table is empty.")
        return
    skip = {c_ for c_ in df.columns if c_ == "id" or c_.startswith("id_") or c_.endswith("_id") or c_ in {"meta", "m"}}
    dates = [x for x in df.columns if pd.api.types.is_datetime64_any_dtype(df[x]) and df[x].notna().any()]
    nums = [x for x in df.columns if pd.api.types.is_float_dtype(df[x]) and df[x].notna().any() and x not in skip]
    cats = [x for x in df.columns if x not in dates and x not in nums and x not in skip and df[x].astype(str).ne("").any()]
    nice = lambda s: s.replace("_", " ").capitalize()  # noqa: E731
    x = pick_in(c[1], "Group by", [*dates, *cats], f"rb_x_{ds}", nice)
    y = pick_in(c[2], "Measure", ["Count", *nums], f"rb_y_{ds}", nice)
    ag = c[3].selectbox("As", ["sum", "mean", "min", "max"], format_func={"sum": "Total", "mean": "Average", "min": "Lowest", "max": "Highest"}.get, key="rb_a", disabled=y == "Count")
    gr = c[4].selectbox("Dates by", ["Month", "Week", "Day"], key="rb_g", disabled=x not in dates)
    v = between(df, x if x in dates else (dates[0] if dates and dates[0] != "created_date" else x), d0, d1) if x in dates or (dates and dates[0] != "created_date") else df
    k = v[x].dt.to_period({"Month": "M", "Week": "W", "Day": "D"}[gr]) if x in dates else v[x].astype(str).replace("", "Not set")
    g = v.groupby(k).size() if y == "Count" else v.groupby(k)[y].agg(ag)
    if g.empty:
        st.caption("No data in this period.")
        return
    lab = "Count" if y == "Count" else nice(y)
    if x in dates:
        g = g.sort_index()
        fig = go.Figure(go.Bar(x=[str(p).split("/")[0] for p in g.index], y=g.values, marker_color=SERIES[0], hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>"))
        fig.update_xaxes(type="category")
        fig.update_yaxes(title=lab)
        chart(fig, "rb", 360)
    else:
        g = g.sort_values(ascending=False)
        hbar(g.head(20).index, g.head(20), "rb", d=0 if y == "Count" else 1)
        if len(g) > 20:
            st.caption(f"Showing the top 20 of {len(g)}. The table has all of them.")
    out = pd.DataFrame({nice(x): [str(p) for p in g.index], lab: g.values.astype(float)})
    table(out, {nice(x): (nice(x), "t"), lab: (lab, "n2")})
    csv_button(out, "report.csv", "rb_csv")


# ---------- Backup ----------
def page_backup():
    title("Backup", "A copy of every table in one Excel file. The same file restores the app.")
    if not is_admin():
        st.info("Sign in as admin in the sidebar to export or restore data.", icon=":material/lock:")
        return
    h("Export")
    if st.button("Prepare Excel backup", icon=":material/inventory_2:"):
        with st.spinner("Building the file"):
            st.session_state["bk"] = (export_xlsx(), f"brewery_backup_{now():%Y%m%d_%H%M}.xlsx")
    if "bk" in st.session_state:
        st.download_button("Download backup", st.session_state["bk"][0], st.session_state["bk"][1], "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    if locked("restore a backup"):
        return
    h("Restore")
    st.write("Restoring replaces the tables that are in the file. A copy of the current data is saved below first, so you can go back.")
    d = db()
    with d.engine.connect() as c:
        saved = [dict(r) for r in c.execute(text(f"SELECT {d.pk['admin_backups']} AS i, filename, uploaded_at, note FROM admin_backups ORDER BY 1 DESC")).mappings()]
    up = st.file_uploader("Backup file", type=["xlsx"], key=f"bku_{st.session_state.get('bk_n', 0)}")
    done = lambda x: st.session_state.update(bk_n=st.session_state.get("bk_n", 0) + 1)  # noqa: E731
    say = lambda x: f"Restored {plural(sum(x.values()), 'row')} in {plural(len(x), 'table')}."  # noqa: E731
    if up:
        with st.container(horizontal=True):
            if st.button("Keep this file in the app", icon=":material/save:"):
                act(lambda: store_backup(up.getvalue(), up.name, ""), "Backup stored.", done)
            if confirm("Restore this file", f"Replace the current data with {up.name}?", "bk_go", "Replace the data"):
                act(lambda: restore_xlsx(up.getvalue(), up.name), say, done)
    if saved:
        by = {str(r["i"]): r for r in saved}
        i = pick("Stored copies", by, "bk_sel", lambda x: f"{str(by[x]['uploaded_at'])[:16]}, {by[x]['filename']}")
        if txt(by[i]["note"]):
            st.caption(by[i]["note"])

        def content():
            with d.engine.connect() as c:
                return bytes(c.execute(text(f"SELECT content FROM admin_backups WHERE {d.pk['admin_backups']} = :i"), {"i": int(i)}).scalar())
        with st.container(horizontal=True):
            if confirm("Restore this copy", f"Replace the current data with {by[i]['filename']}?", "bk_go2", "Replace the data"):
                act(lambda: restore_xlsx(content(), by[i]["filename"]), say)
            if st.button("Get file", key=f"bk_get_{i}", icon=":material/download:"):
                st.session_state["bk_f"] = (i, content(), by[i]["filename"])
            if st.session_state.get("bk_f", (None,))[0] == i:
                st.download_button("Download copy", st.session_state["bk_f"][1], st.session_state["bk_f"][2])
            if confirm("Delete copy", f"Delete {by[i]['filename']}? This can't be undone.", "bk_x", "Delete", icon=":material/delete:"):
                def rm():
                    with tx() as t:
                        t.delete("admin_backups", i)
                act(rm, "Copy deleted.")


# =====================================================================
# 4d. GESTÃO: planejamento, pedidos a receber, rastreio
# =====================================================================
def goto(page, state):
    st.session_state.update(state)
    st.switch_page(PAGES[page])


def day_name(d):
    return "Today" if d == today() else ("Tomorrow" if d == today() + timedelta(days=1) else f"{d:%a %d %b}")


def attention_list(limit=8):
    """O que pede uma decisão, com o botão que leva ao lugar certo."""
    items = attention()
    h("Needs attention")
    if not items:
        st.caption("Nothing. Tanks, stock and orders are in line with the plan.")
        return
    more = st.session_state.get("att_all", False)
    for i, (urgent, msg, page, state) in enumerate(items if more else items[:limit]):
        c = st.columns([5, 1], vertical_alignment="center")
        c[0].markdown(f"<div class='att{' ur' if urgent else ''}'>{esc(msg)}</div>", unsafe_allow_html=True)
        if c[1].button("Open", key=f"att_{i}", width="stretch"):
            goto(page, state)
    if len(items) > limit:
        st.toggle(f"Show all {len(items)}", key="att_all")


# ---------- Planejamento ----------
def page_planning():
    need("production_batches", "production_events", "equipment", "recipes", "recipe_items", "ingredients", "suppliers", "purchase_orders", "purchase_order_items", "purchases", "composite_products", "composite_product_items", "production_keg_runs", "calendar_events", "serving_tanks")
    title("Planning", "Which beer goes in which tank, when, and what has to be bought for it.")
    c = st.columns([3, 1], vertical_alignment="center")
    with c[0]:
        sec = sections("pl_sec", ["Tank plan", "Materials", "Today"])
    if can_write() and c[1].button("Plan a brew", icon=":material/add:", type="primary", width="stretch"):
        goto("production", {"prod_sec": "New batch"})
    {"Tank plan": tank_plan, "Materials": materials_sec, "Today": today_sec}[sec]()


def gantt(plan, days):
    """Um tanque por linha. Cheio: no tanque agora. Apagado: tanque anterior da mesma cerveja. Claro: planejado. Vermelho: conflito."""
    live = [x["brewed"] for x in plan if x.get("brewed")]
    t0 = max(min([today() - timedelta(days=7), *(d - timedelta(days=1) for d in live)]), today() - timedelta(days=45))  # mostra o ciclo desde o brew
    t1 = today() + timedelta(days=days)
    bad = {x["id"] for p in clashes(plan) for x in p}
    rows = [n for n in tanks()["name"] if n]
    past = [{**x, "vessel": v, "start": d0, "end": d1, "due": d1} for x in plan for v, d0, d1 in x.get("path", [])]
    rows += [x["vessel"] for x in [*plan, *past] if x["vessel"] and x["vessel"] not in rows]
    rows = list(dict.fromkeys(rows)) + [f"No tank: {x['name']} (#{x['id']})" for x in plan if not x["vessel"]]
    fig = go.Figure()

    def words(x, name):
        age = f"Brewed {x['brewed']:%d %b}, day {(today() - x['brewed']).days}" if x.get("brewed") else ""
        return [x["label"], f"{x['start']:%d %b}", f"{x['due']:%d %b}", fmt(x["volume"]) + " L", "Moved on to the next tank" if name == "Earlier tank" else "Overdue" if x["late"] else "Serving" if x.get("serving") else x.get("stage") or name, age]
    for xs, fill, ink, name in ((past, "#7FA9AE", "#16242B", "Earlier tank"), ([x for x in plan if not x["planned"]], "#2A7A82", "#FFFFFF", "In the tank now"), ([x for x in plan if x["planned"]], "#C9DADB", INK, "Planned")):
        ps = [x for x in xs if x["end"] > t0 and x["start"] < t1]
        if not ps:
            continue
        red = [x["id"] in bad and name != "Earlier tank" for x in ps]
        st_ = [max(x["start"], t0) for x in ps]
        en_ = [min(x["end"], t1) for x in ps]
        fig.add_trace(go.Bar(orientation="h", name=name, y=[x["vessel"] or f"No tank: {x['name']} (#{x['id']})" for x in ps], base=[f"{d:%Y-%m-%d}" for d in st_], x=[(e - d).days * 86400000 for d, e in zip(st_, en_)], width=0.62,
                             marker=dict(color=fill, line=dict(color=["#C0303F" if r else "rgba(0,0,0,0)" for r in red], width=[3 if r else 1 for r in red])), text=[x["name"] + (f", day {(today() - x['brewed']).days}" if x.get("brewed") and name == "In the tank now" else "") for x in ps], textposition="inside", insidetextanchor="start", textfont_color=ink, constraintext="inside",
                             customdata=[words(x, name) for x in ps], hovertemplate="%{customdata[0]}<br>%{customdata[1]} to %{customdata[2]}, %{customdata[3]}<br>%{customdata[4]}<br>%{customdata[5]}<extra></extra>"))
    fig.add_vline(x=f"{today():%Y-%m-%d}", line=dict(color="#D9692A", width=2))
    fig.update_layout(barmode="overlay", showlegend=True)
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=rows[::-1], range=[-0.5, len(rows) - 0.5], ticks="outside", ticklen=8, tickcolor="rgba(0,0,0,0)")
    fig.update_xaxes(type="date", range=[f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}"], tickformat="%d %b")
    chart(fig, "pl_gantt", max(180, 38 * len(rows) + 70))


def tank_plan():
    plan = schedule()
    if not plan and not serving():
        st.info("No beer in the tanks and no brew planned. Use Plan a brew to start.")
        return
    c = st.columns([1, 3])
    days = pick_in(c[0], "Show", [30, 60, 90, 180], "pl_days", lambda x: f"Next {x} days", index=1)
    gantt(plan + serving_plan(), days)
    for a, b in clashes(plan + serving_plan()):
        st.warning(f"{a['label']} and {b['label']} overlap in {a['vessel']} from {b['start']:%d %b} to {min(a['end'], b['end']):%d %b}.", icon=":material/warning:")
    planned = sorted((x for x in plan if x["planned"]), key=lambda x: x["start"])
    a, b = st.columns([1.5, 1], gap="large")
    with a:
        h("Coming up")
        ev = [(x["start"], "Brew", x["label"], x["vessel"] or "No tank", x["volume"]) for x in planned] + [(x["due"], "Tank overdue" if x["late"] else "Tank free", x["label"], x["vessel"], x["volume"]) for x in plan if x["vessel"]]
        table(pd.DataFrame(sorted(ev, key=lambda x: (x[0], x[1])), columns=["d", "k", "b", "v", "l"]), {"d": ("Date", "date"), "k": ("What", "t"), "b": ("Batch", "t"), "v": ("Tank", "t"), "l": ("Liters", "n0")})
    with b:
        if plan:
            plan_form(plan)


@st.fragment
def plan_form(plan):
    h("Change the plan")
    if locked("change the plan"):
        return
    by = {x["id"]: x for x in sorted(plan, key=lambda x: (not x["planned"], x["start"]))}
    i = pick("Batch", by, "pl_sel", lambda k: f"{by[k]['label']}, {'planned' if by[k]['planned'] else 'in ' + (by[k]['vessel'] or 'no tank')}")
    x = by[i]
    r = batches().set_index("id_batch", drop=False).loc[i].to_dict()
    if not x["planned"]:
        d = st.date_input("Leaves the tank on", x["due"], key=f"pf_e_{i}_{x['due']}")

        def keep():
            with tx() as t:
                fresh_batch(t, r)
                t.update("production_batches", i, {"planned_end": d})
        if st.button("Save date", type="primary", key=f"pf_g_{i}"):
            act(keep, "Plan updated.")
        return
    stamp = f"{i}_{x['start']}_{x['due']}_{x['vessel']}"
    c = st.columns(2)
    d = c[0].date_input("Brew on", x["start"], key=f"pf_d_{stamp}")
    n = c[1].number_input("Days in the tank", min_value=1, value=max((x["due"] - x["start"]).days, 1), step=1, key=f"pf_n_{stamp}", help="Starts from the recipe, or from how long earlier batches of it took")
    opts = {v: (f, cap) for f, v, cap in free_tanks(x["volume"], d, n, skip=i)}
    lab = lambda v: "Decide later" if not v else f"{v}, {fmt(opts[v][1])} L, {'free' if opts[v][0] == d else 'free from ' + format(opts[v][0], '%d %b')}" if v in opts else v  # noqa: E731
    names = ["", *opts] + ([x["vessel"]] if x["vessel"] and x["vessel"] not in opts else [])
    v = st.selectbox("Tank", names, index=names.index(x["vessel"]) if x["vessel"] in names else 0, format_func=lab, key=f"pf_v_{stamp}")
    if v in opts and opts[v][0] > d:
        st.warning(f"{v} is taken on these days. It's free for {n} days from {opts[v][0]:%d %b}.")
    if not opts:
        st.warning(f"No fermenter holds {fmt(x['volume'])} L.")
    if st.button("Save plan", type="primary", key=f"pf_s_{i}"):
        act(lambda: reschedule(r, d, n, v), f"{r['recipe_name']} planned for {d:%d %b}.")


def materials_sec():
    c = st.columns([1, 3], vertical_alignment="bottom")
    days = pick_in(c[0], "Brews in the", [14, 30, 60, 90], "mp_days", lambda x: f"Next {x} days", index=2)
    df, unknown, _ = materials_plan(days)
    if unknown:
        st.warning("These recipe or packaging items aren't registered in Ingredients, so they aren't counted: " + ", ".join(unknown) + ".")
    if df.empty:
        st.info("No brew planned in this period. Plan one, and this page tells you what is missing and when to order it.")
        return
    short = df[df["buy"] > 0]
    late = short[short["order_by"] < pd.Timestamp(today())]
    c = st.columns(4)
    c[0].metric("Ingredients needed", len(df))
    c[1].metric("Short", len(short))
    c[2].metric("To buy", money(short["cost"].sum()), help="At today's cost, filling up to the minimum stock")
    c[3].metric("Order by", f"{short['order_by'].min():%d %b}" if len(short) else "Nothing to order")
    if len(late):
        st.warning(f"Order now, or the brew date moves: {', '.join(late['name'])}. The supplier needs longer than the days left.", icon=":material/schedule:")
    slow = df[df["state"] == "Arrives too late"]
    if len(slow):
        st.warning(f"On order, but it arrives after the brew: {', '.join(slow['name'])}. Ask the supplier for an earlier delivery, or move the brew.")
    short_day = lambda c: ["" if pd.isna(x) else f"{x:%d %b}" for x in df[c]]  # noqa: E731
    table(df.assign(buy=df["buy"].where(df["buy"] > 0), o=short_day("order_by"), s=short_day("short_on")), {"name": ("Ingredient", "t"), "state": ("Status", "t"), "buy": ("Buy", "n1"), "unit": ("Unit", "t"), "o": ("Order by", "t"), "s": ("Runs out", "t"), "need": ("Needed", "n1"), "stock": ("In stock", "n1"), "incoming": ("On order", "n1"), "after": ("Left after", "n1"), "supplier": ("Supplier", "t"), "batches": ("For", "t")})
    st.caption("Counts the recipes of the planned brews and the packaging of the beer in the tanks, at 95 % yield. Delivery times come from Purchases, Suppliers.")
    csv_button(df.drop(columns="id"), "materials.csv", "mp_csv")
    if len(short):
        order_form(short)


@st.fragment
def order_form(short):
    """Transforma a falta em pedido, um fornecedor por vez."""
    h("Order what is short")
    if locked("place an order"):
        return
    sup = {s or "No supplier": g for s, g in short.groupby("supplier")}
    c = st.columns([2, 1.2, 1.2, 2])
    s = pick_in(c[0], "Supplier", sup, "of_s", lambda x: f"{x} ({len(sup[x])})")
    if s == "No supplier":
        st.info("Set the supplier of these in Ingredients: " + ", ".join(sup[s]["name"]) + ".")
        return
    ld = T("suppliers").set_index("name")["lead_days"]
    ld = int(num(ld.get(s), 7) or 7) if s in ld.index else 7
    no = c[1].text_input("Order number", key=f"of_n_{s}")
    exp = c[2].date_input("Arrives on", today() + timedelta(days=ld), key=f"of_e_{s}")
    notes = c[3].text_input("Notes", key=f"of_o_{s}")
    ing = Ing(lambda r: norm(r["supplier_name"]) == norm(s))
    last = last_prices()
    key = f"of_{s}_{len(open_orders())}"
    ls = lines(key, ing.opts, ing.label, ing.unit, [{"item": r["id"], "qty": float(-(-r["buy"] // 1)), "price": num(last.get(r["name"]), ing.cost(r["id"]))} for r in sup[s].to_dict("records")],
               price=lambda i: num(last.get(ing.by[i]["name"])), price_label=f"Price per unit, {CUR}")
    st.write(f"About **{money(sum(x['qty'] * x['price'] for x in ls))}** before freight. Round the quantities up to full bags.")
    if ls:
        with st.expander("Text for the email to the supplier"):
            st.code("\n".join(f"{ing.by[x['item']]['name']}: {fmt(x['qty'])} {x['unit']}" for x in ls), language=None)
    if st.button("Place order", type="primary", key="of_go"):
        act(lambda: place_order(s, no.strip(), today(), exp, notes, ing.rows(ls)), f"Order to {s} saved. Receive it in Purchases, On order, when it arrives.", lambda _: clear_lines(key))


# ---------- Pedidos a receber ----------
def last_prices():
    p = purchases_flat()
    if p.empty or "unit_price" not in p:
        return {}
    return p[p["transaction_type"] == "Purchase"].sort_values("date").drop_duplicates("ingredient", keep="last").set_index("ingredient")["unit_price"].to_dict()


def lot_fields(ls, key, label):
    """Lote e validade de cada item recebido. Devolve as linhas com lot e expiry."""
    if not ls:
        return ls
    with st.expander("Lot numbers and expiry dates", expanded=True):
        st.caption("The number printed on the bag. It's what lets you trace a bad lot to the beer and the customer.")
        out = []
        for j, x in enumerate(ls):
            c = st.columns([3, 2, 1.6], vertical_alignment="center")
            c[0].write(label(x["item"]))
            lot = c[1].text_input("Lot", key=f"lt_{key}_{x['item']}_{j}", placeholder="Lot number", label_visibility="collapsed")
            exp = c[2].date_input("Expires", None, key=f"le_{key}_{x['item']}_{j}", label_visibility="collapsed")
            out.append({**x, "lot": lot.strip(), "expiry": exp})
    return out


def on_order_sec():
    o = open_orders()
    if o.empty:
        st.info("No order on its way. Place one in Planning, Materials, or choose Ordered in New purchase.")
        return
    g = o.assign(v=o["quantity"] * o["unit_price"].fillna(0)).groupby("id_purchase_order", as_index=False).agg(supplier=("supplier", "first"), no=("order_number", "first"), date=("date", "first"), exp=("expected_date", "first"), n=("ingredient", "count"), v=("v", "sum"), notes=("notes", "first")).sort_values("exp")
    g["state"] = ["Late" if as_date(d) and as_date(d) < today() else "On its way" for d in g["exp"]]
    table(g, {"supplier": ("Supplier", "t"), "no": ("Order", "t"), "date": ("Ordered", "date"), "exp": ("Arrives", "date"), "state": ("Status", "t"), "n": ("Items", "n0"), "v": (f"Value, {CUR}", "n0"), "notes": ("Notes", "t")})
    by = {r["id_purchase_order"]: r for r in g.to_dict("records")}
    if locked("receive an order"):
        return
    i = pick("Order", by, "oo_sel", lambda x: f"{by[x]['supplier']}, {by[x]['no'] or '#' + x}, {day(by[x]['exp']) or 'no date'}")
    receive_form(i, by[i], o[o["id_purchase_order"] == i])


@st.fragment
def receive_form(i, r, it):
    h("Receive this order")
    ing, key = Ing(), f"rc_{i}"
    c = st.columns([1.2, 1, 1, 2])
    no = c[0].text_input("Order or invoice number", r["no"], key=f"{key}_no")
    d = c[1].date_input("Arrived on", today(), key=f"{key}_d")
    fr = c[2].number_input(f"Freight, {CUR}", min_value=0.0, step=10.0, key=f"{key}_f")
    notes = c[3].text_input("Notes", txt(r["notes"]), key=f"{key}_nt")
    asked = {}
    for x in it.to_dict("records"):
        k = ing.key(x["ingredient"])
        q = convert(num(x["quantity"]), x["unit"], ing.unit(k)) if k in ing.by else None
        a = asked.setdefault(k, {"item": k, "qty": 0.0, "price": num(x["unit_price"]), "unit": x["unit"]})
        a["qty"] += num(x["quantity"]) if q is None else q
    ls = lines(key, ing.opts, ing.label, ing.unit, list(asked.values()), price=lambda k: 0.0, hint=lambda k, q: (f"{fmt(asked[k]['qty'])} ordered.", abs(q - asked[k]["qty"]) > 1e-9) if k in asked else ("Not in the order.", True), price_label=f"Price per unit, {CUR}")
    ls = lot_fields(ls, key, ing.label)
    got = {}
    for x in ls:
        got[x["item"]] = got.get(x["item"], 0) + x["qty"]
    left = [{"row": ing.by[k], "qty": a["qty"] - got.get(k, 0), "price": a["price"]} for k, a in asked.items() if k in ing.by and a["qty"] - got.get(k, 0) > 1e-9]
    rest = None
    if left and ls:
        c = st.columns([2, 1], vertical_alignment="center")
        if c[0].checkbox("The rest is still coming: " + ", ".join(f"{fmt(x['qty'])} {x['row']['unit']} {x['row']['name']}" for x in left), key=f"{key}_r"):
            rest = {"lines": left, "date": r["date"], "expected": c[1].date_input("Arrives on", today() + timedelta(days=7), key=f"{key}_re")}
    mixed = fr and len({x["unit"] for x in ls}) > 1
    pl = purchase_lines(ls, fr, "Value" if mixed and sum(x["qty"] * x["price"] for x in ls) else "Quantity")
    st.write(f"Total **{money(sum(x['total'] for x in pl), 2)}**, freight included." + (" Freight is split by value, because the units differ." if mixed else ""))
    with st.container(horizontal=True):
        if st.button("Receive into stock", type="primary", key=f"{key}_go"):
            def save():
                if not pl:
                    raise UserError("Add at least one item with a quantity.")
                return save_purchase("Purchase", r["supplier"], no.strip(), d, fr, notes, ing.rows(pl), po=i, rest=rest)
            act(save, f"Order from {r['supplier']} received and stock updated.", lambda _: clear_lines(key))
        if confirm("Cancel order", f"Cancel the order to {r['supplier']}? Stock doesn't change.", f"{key}_x", "Cancel the order"):
            def rm():
                with tx() as t:
                    if txt(t.get("purchase_orders", i).get("transaction_type")) != "Ordered":
                        raise UserError("This order was already received or cancelled.")
                    t.delete_where("purchase_order_items", "purchase_order_id", i)
                    t.delete("purchase_orders", i)
            act(rm, "Order cancelled.", lambda _: clear_lines(key))


# ---------- Rastreio ----------
def page_trace():
    need("production_batches", "production_events", "production_consumptions", "production_keg_runs", "purchase_orders", "purchase_order_items", "purchases", "ingredients", "composite_inventory", "composite_products", "sales_orders", "sales_order_items", "customers", "serving_tanks")
    title("Traceability", "From a supplier's lot to the customer, and back.")
    sec = sections("tr_sec", ["From a beer batch", "From an ingredient lot"])
    {"From a beer batch": trace_batch, "From an ingredient lot": trace_lot}[sec]()


def show_forward(bids, key):
    sent, live = trace_forward(bids)
    c = st.columns(3)
    c[0].metric("Units delivered", fmt(sent["units"].sum()))
    c[1].metric("Customers", sent["customer"].nunique())
    c[2].metric("Units still in stock", fmt(live["units"].sum()))
    lab = batches().set_index("id_batch")["label"].to_dict()
    h("Who received it")
    many = {"batch": ("Batch", "t")} if len(bids) > 1 else {}
    table(sent.assign(batch=sent["batch"].map(lab)), {"customer": ("Customer", "t"), "product": ("Product", "t"), "units": ("Units", "n0"), "date": ("Delivered", "date"), "order": ("Order", "t"), **many, "how": ("Source", "t"), "email": ("Email", "t"), "phone": ("Phone", "t")}, empty="Nothing delivered to a customer yet.")
    if len(sent):
        if (sent["how"] == "Estimated").any():
            st.caption("Estimated: delivered before the app recorded the batch. The app assumes the oldest units left first.")
        csv_button(sent.drop(columns="batch").assign(batch=sent["batch"].map(lab)), "recall_list.csv", key, "Download contact list")
    f = fills()
    f = f[f["batch_id"].isin(bids)]
    if len(f):
        h("Served in the bar")
        table(f.assign(batch=f["batch_id"].map(lab)), {"vessel": ("Tank", "t"), **many, "filled_date": ("From", "date"), "emptied_date": ("Until", "date"), "filled_l": ("Beer, L", "n0"), "remaining_l": ("Left, L", "n0")})
    if len(live):
        h("Where the rest is")
        table(live.assign(batch=live["batch"].map(lab)), {"product": ("Product", "t"), "warehouse": ("Warehouse", "t"), "units": ("Units", "n0"), **many})


def trace_batch():
    b = batches()
    b = b[b["brewed_volume_l"].fillna(0) > 0]
    if b.empty:
        st.info("Record a brew first.")
        return
    by = {r["id_batch"]: r for r in b.iloc[::-1].to_dict("records")}
    i = pick("Batch", by, "tr_b", lambda x: f"{by[x]['label']}, {day(brew_dates().get(x))}")
    show_forward([i], "tr_csv")
    h("What went into it")
    st.caption("The app assumes the oldest bag is used first.")
    cs = T("production_consumptions")
    rows = []
    for x in cs[cs["batch_id"] == i].to_dict("records"):
        rec = {r["lot"]: r for r in lot_receipts(x["ingredient_name"])}
        for lot, q in meta(x["meta"]).get("lots") or [["", num(x["quantity"])]]:
            r = rec.get(lot, {})
            rows.append({"n": x["ingredient_name"], "q": q, "u": x["unit"], "lot": lot or "Not recorded", "s": r.get("supplier", ""), "d": r.get("date")})
    table(pd.DataFrame(rows), {"n": ("Ingredient", "t"), "q": ("Qty", "n2"), "u": ("Unit", "t"), "lot": ("Lot", "t"), "s": ("Supplier", "t"), "d": ("Bought", "date")}, empty="No materials recorded for this batch.")
    br, keg, sv, loss, left, gap = mass_balance(by[i])
    h("Where the liters went")
    table(pd.DataFrame([{"b": br, "k": keg, "s": sv, "l": loss, "t": left, "g": gap}]), {"b": ("Brewed, L", "n0"), "k": ("Packaged, L", "n0"), "s": ("Serving tanks, L", "n0"), "l": ("Recorded loss, L", "n0"), "t": ("In the tank, L", "n0"), "g": ("Unexplained, L", "n0")})


def trace_lot():
    ing = ingredients().sort_values("name")
    by = {r["id_ingredient"]: r for r in ing.to_dict("records")}
    used = {norm(n) for n in purchases_flat().query("transaction_type == 'Purchase'")["ingredient"].dropna()}
    by = {k: r for k, r in by.items() if norm(r["name"]) in used}
    if not by:
        st.info("Record a purchase first, with the lot number from the bag.")
        return
    c = st.columns(2)
    i = pick_in(c[0], "Ingredient", by, "tr_i", lambda x: by[x]["name"])
    rec = lot_receipts(by[i]["name"])[::-1]
    lots = {}
    for r in rec:
        lots.setdefault(r["lot"], r)
    lot = pick_in(c[1], "Lot", lots, f"tr_l_{i}", lambda x: f"{x}, {lots[x]['supplier']}, {day(lots[x]['date'])}")
    r = lots[lot]
    st.caption(f"{fmt(r['qty'])} {r['unit']} from {r['supplier'] or 'an unknown supplier'}" + (f", expires {day(r['expiry'])}" if day(r["expiry"]) else "") + f". {fmt(sum(q for n, q in lots_on_hand(by[i]) if n == lot))} {by[i]['unit']} of it still in stock.")
    u = lot_users(by[i]["name"], lot)
    h("Beer made with it")
    table(u, {"label": ("Batch", "t"), "qty": ("Used", "n2"), "unit": ("Unit", "t"), "date": ("Date", "date"), "how": ("Source", "t")}, empty="No batch used this lot.")
    if (u["how"] == "Possible").any():
        st.caption("Possible: the batch used this ingredient after the lot arrived, before the app recorded lots.")
    if len(u):
        show_forward(list(dict.fromkeys(u["batch"])), "tr_csv2")


# ---------- Margens ----------
def an_margins(d0, d1):
    m = margins(d0, d1)
    if m.empty:
        st.info("Create a product with a list price in Products to see its margin.")
        return
    c = st.columns(4)
    s = m[m["units"] > 0]
    cost_ = (s["cost"] * s["units"]).sum()
    c[0].metric("Sales", money(s["sales"].sum()), help=f"Confirmed and delivered orders in {CUR}")
    c[1].metric("Materials and packaging", money(cost_))
    c[2].metric("Gross profit", money(s["profit"].sum()), help="Before wages, energy, rent and alcohol duty")
    c[3].metric("Gross margin", f"{s['profit'].sum() / s.loc[s['profit'].notna(), 'sales'].sum() * 100:.0f} %" if s["profit"].notna().any() and s.loc[s["profit"].notna(), "sales"].sum() else "Unknown")
    x, y = m[m["pct"].notna()].sort_values("pct", ascending=False), m[m["perl"].notna()].sort_values("perl", ascending=False)
    a, b = st.columns(2, gap="large")
    with a:
        h("Margin, % of the price")
        if x.empty:
            st.caption("Add list prices in Products.")
        else:
            hbar(x.head(12)["name"], x.head(12)["pct"], "mg_p", "%")
    with b:
        h(f"Gross profit per liter, {CUR}")
        if y.empty:
            st.caption("Add list prices in Products.")
        else:
            hbar(y.head(12)["name"], y.head(12)["perl"], "mg_l", CUR, 1)
    table(m.sort_values("sales", ascending=False), {"name": ("Product", "t"), "beer": ("Beer", "n2"), "pack": ("Packaging", "n2"), "cost": ("Cost", "n2"), "price": ("Average price", "n2"), "gain": ("Profit per unit", "n2"), "pct": ("Margin, %", "n0"), "units": ("Units sold", "n0"), "sales": ("Sales", "n0"), "profit": ("Profit", "n0"), "missing": ("Cost unknown for", "t")})
    st.caption(f"All in {CUR}. Cost is the recipe and packaging at today's prices. The price is the average sold in this period, or the list price if nothing was sold. Wages, energy, rent and alcohol duty are not included.")


# =====================================================================
# 4e. INVENTÁRIO: contagem física, acerto do estoque e relatório
# =====================================================================
INV_GROUPS = ["Ingredients", "Packaging", "Beer in tanks"]  # barris prontos ficam de fora


def beer_cost_l(r):
    """Custo da cerveja por litro: o material gasto no lote; sem registro, o custo de hoje da receita."""
    v = num(r.get("brewed_volume_l"))
    beer = batch_cost(r["id_batch"])[0]
    if beer > 0 and v > 0:
        return beer / v
    vol = num(T("recipes").set_index("id_recipe")["batch_volume"].to_dict().get(r.get("recipe_id")))
    return recipe_cost(r["recipe_id"])[0] / vol if vol else 0.0


def live_items():
    """Tudo o que há para contar, com a quantidade e o custo que o sistema tem agora."""
    out = []
    for r in ingredients().to_dict("records"):
        if r["status"].lower() == "inactive" and abs(r["stock"]) < 1e-9:
            continue
        out.append({"grp": "Packaging" if r["category"].lower() == "packaging" else "Ingredients", "key": f"i|{r['id_ingredient']}", "name": r["name"], "detail": r["manufacturer"], "category": r["category"] or "Other", "place": "", "unit": r["unit"], "system": r["stock"], "cost": r["cost"]})
    eq = T("equipment").set_index("name")["brewery_id"].to_dict()
    br = dict(zip(T("breweries")["id_brewery"], T("breweries")["name"]))
    for v, x in holding().items():
        place = br.get(sid(eq.get(v)), "No location set")
        out.append({"grp": "Beer in tanks", "key": f"t|{v}|{x['id_batch']}", "name": v, "detail": f"{x['label']}, {x['stage_name'].lower()}", "category": place, "place": place, "unit": "L", "system": num(x["volume"]), "cost": beer_cost_l(x)})
    return sorted(out, key=lambda x: (INV_GROUPS.index(x["grp"]), x["category"].lower(), x["name"].lower()))


def open_count():
    c = T("inventory_counts")
    c = c[c["status"] == "Draft"]
    return c.iloc[-1].to_dict() if len(c) else None


def count_rows(cid=None):
    """Itens de uma contagem, com o valor. Aberta: o sistema ao vivo mais o que já foi contado. Fechada: o que ficou gravado."""
    it = T("inventory_count_items")
    it = it[(it["count_id"] == sid(cid)) & it["grp"].isin(INV_GROUPS)] if cid else it[:0]
    c = T("inventory_counts").set_index("id_count")
    if cid and c.loc[sid(cid), "status"] != "Draft":
        rows = [{"grp": r["grp"], "key": r["item_key"], "name": r["name"], "detail": r["detail"], "category": r["category"], "place": r["place"], "unit": r["unit"], "system": num(r["system_qty"]), "counted": num(r["counted_qty"], None), "cost": num(r["unit_cost"])} for r in it.to_dict("records")]
        rows.sort(key=lambda x: (INV_GROUPS.index(x["grp"]), x["category"].lower(), x["name"].lower()))
    else:
        had = {r["item_key"]: r for r in it.to_dict("records")}
        rows = []
        for x in live_items():
            h_ = had.get(x["key"])
            # o que se moveu depois de contar conta dos dois lados: a diferença é a do momento da contagem
            rows.append({**x, "counted": x["system"] + num(h_["counted_qty"]) - num(h_["system_qty"]) if h_ else None})
    df = pd.DataFrame(rows, columns=["grp", "key", "name", "detail", "category", "place", "unit", "system", "counted", "cost"])
    df["counted"] = df["counted"].astype(float)
    df["final"] = df["counted"].fillna(df["system"])
    df["diff"] = df["counted"] - df["system"]
    df["sv"], df["value"] = df["system"].clip(lower=0) * df["cost"], df["final"].clip(lower=0) * df["cost"]
    df["dv"] = df["value"] - df["sv"]
    return df


def gone_items(cid):
    """Itens contados que já não existem, por exemplo um tanque que trocou de cerveja."""
    it = T("inventory_count_items")
    now_ = {x["key"] for x in live_items()}
    return it[(it["count_id"] == sid(cid)) & it["grp"].isin(INV_GROUPS) & ~it["item_key"].isin(now_)]


def inv_summary(df):
    g = df.groupby("grp").agg(n=("key", "count"), c=("counted", "count"), sv=("sv", "sum"), value=("value", "sum"), dv=("dv", "sum")).reindex(INV_GROUPS).fillna(0)
    return g.reset_index()


def save_count(cid, item, qty):
    """Grava, troca ou apaga (qty None) a contagem de um item."""
    with tx() as t:
        if txt(t.get("inventory_counts", cid).get("status")) != "Draft":
            raise UserError("This count is already closed.")
        t.touched.add("inventory_count_items")
        t.c.execute(text("DELETE FROM inventory_count_items WHERE count_id = :c AND item_key = :k"), {"c": int(cid), "k": item["key"]})
        if qty is None:
            return
        if qty < 0:
            raise UserError("A count can't be negative.")
        kind, *ref = item["key"].split("|")
        if kind == "t":
            x = holding().get(ref[0])
            if x and x.get("fill") and qty > x["filled"] + 1e-6:
                raise UserError(f"Only {fmt(x['filled'])} L went into {ref[0]}.")
        t.insert("inventory_count_items", {"count_id": cid, "grp": item["grp"], "item_key": item["key"], "name": item["name"], "detail": item["detail"], "category": item["category"], "place": item["place"], "unit": item["unit"],
                                           "system_qty": item["system"], "counted_qty": qty, "unit_cost": item["cost"], "counted_by": t.user, "counted_at": now()})


def close_count(cid):
    """Fecha a contagem: acerta o estoque e os tanques pela diferença e grava o retrato do inventário."""
    gone = gone_items(cid)
    if len(gone):
        raise UserError("These changed after they were counted: " + ", ".join(gone["name"]) + ". Remove their counts first, below.")
    df = count_rows(cid)
    if not df["counted"].notna().any():
        raise UserError("Nothing was counted yet.")
    idx = ingredients().set_index("id_ingredient", drop=False)
    with tx() as t:
        c = t.get("inventory_counts", cid)
        if txt(c.get("status")) != "Draft":
            raise UserError("This count is already closed.")
        d, ref = as_date(c["count_date"], today()), {"ref_table": "inventory_counts", "ref_id": cid}
        moves = []
        for x in df[df["diff"].abs() > 1e-9].to_dict("records"):
            kind, *k = x["key"].split("|")
            if kind == "i":
                moves.append((idx.loc[k[0]].to_dict(), x["diff"]))
            else:
                count_tank(t, "|".join(k[:-1]), k[-1], x["diff"], d, cid)
        move_stock(t, moves, reason="Stock Count", movement_date=d, notes=f"Inventory count #{cid}", **ref)
        t.delete_where("inventory_count_items", "count_id", cid)
        t.insert_many("inventory_count_items", [{"count_id": cid, "grp": x["grp"], "item_key": x["key"], "name": x["name"], "detail": x["detail"], "category": x["category"], "place": x["place"], "unit": x["unit"], "system_qty": x["system"], "counted_qty": None if x["counted"] != x["counted"] else x["counted"], "unit_cost": x["cost"]} for x in df.to_dict("records")])
        t.update("inventory_counts", cid, {"status": "Closed", "closed_by": t.user, "closed_at": now()})
    return int((df["diff"].abs() > 1e-9).sum())


def count_tank(t, vessel, bid, delta, day_, cid):
    """Acerta os litros de um tanque. O que falta entra como perda do lote."""
    x = holding().get(vessel)
    if not x or x["id_batch"] != bid:
        raise UserError(f"{vessel} changed after it was counted. Reload the page.")
    if "fill" in x:  # tanque de serviço
        i, r = serving_row(t, x, vessel)
        left = max(num(r["remaining_l"]) + delta, 0)
        lv = [p for p in meta(r.get("levels")).get("levels", []) if p[0] != f"{day_:%Y-%m-%d}"] + [[f"{day_:%Y-%m-%d}", left]]
        t.update("serving_tanks", i, {"remaining_l": left, "levels": json.dumps({"levels": sorted(lv)})})
        return
    b = fresh_batch(t, x)
    loss = num(b["loss_l"]) - delta
    log_event(t, b, "Stock count", day_, {"delta_l": delta, "loss_l": -delta}, notes=f"Inventory count #{cid}")
    t.update("production_batches", b["id_batch"], {"volume_remaining_l": max(b["volume"] + delta, 0), "loss_l": max(loss, 0)})


# ---------- Relatórios ----------
def inv_head(c):
    if c is None:
        return "System numbers, not counted", now()
    return ("Draft, count not closed" if c["status"] == "Draft" else f"Closed by {c['closed_by'] or 'unknown'} on {day(c['closed_at'])}"), as_date(c["count_date"], today())


def inv_pdf(df, c):
    s, (state, when) = inv_summary(df), inv_head(c)

    def q(v):
        return "-" if v is None or v != v else fmt(v, 0 if abs(v) >= 100 else None)

    def build(p, table, Spacer, Image, W, mm):
        out = [p("Inventory report", "t"), p(f"{day(when)}. {state}. All values in {CUR}, at cost, before VAT and alcohol duty.", "g"), Spacer(1, 4 * mm)]
        out.append(table(["", "Items", "Counted", "System", "Inventory", "Difference"], [[r["grp"], fmt(r["n"]), fmt(r["c"]), fmt(r["sv"], 0), fmt(r["value"], 0), fmt(r["dv"], 0)] for r in s.to_dict("records")], [3.4, 1.2, 1.4, 2, 2, 2], nums=(1, 2, 3, 4, 5),
                         total=["Total", fmt(s["n"].sum()), fmt(s["c"].sum()), fmt(s["sv"].sum(), 0), fmt(s["value"].sum(), 0), fmt(s["dv"].sum(), 0)]))
        if c is not None and len(df) > df["counted"].count():
            out.append(p("Items that were not counted keep the system quantity and are marked with a dash.", "g"))
        tk = df[df["grp"] == "Beer in tanks"]
        out.append(p("Beer in tanks", "h"))
        if len(tk):
            for pl, g in tk.groupby("place", sort=False):
                out.append(p(pl, "b"))
                out.append(table(["Tank", "Batch", "System, L", "Counted, L", f"{CUR} per L", "Value"], [[r["name"], r["detail"], q(r["system"]), q(r["counted"]), fmt(r["cost"], 2), fmt(r["value"], 0)] for r in g.to_dict("records")], [1.8, 4.4, 1.5, 1.6, 1.5, 1.5], nums=(2, 3, 4, 5),
                                 total=["Total", "", q(g["system"].sum()), q(g["final"].sum()) if g["counted"].notna().any() else "-", "", fmt(g["value"].sum(), 0)]))
            out.append(p(f"Total in tanks: {fmt(tk['final'].sum(), 0)} L, {fmt(tk['value'].sum(), 0)} {CUR}", "b"))
        else:
            out.append(p("No beer in the tanks.", "g"))
        bad = df[df["diff"].abs() > 1e-9].sort_values("dv", key=abs, ascending=False)
        if len(bad):
            out += [p("Differences", "h"), table(["Item", "Unit", "System", "Counted", "Difference", "Value"], [[r["name"], r["unit"], q(r["system"]), q(r["counted"]), ("+" if r["diff"] > 0 else "") + q(r["diff"]), fmt(r["dv"], 0)] for r in bad.to_dict("records")], [4.2, 1, 1.5, 1.5, 1.6, 1.5], nums=(2, 3, 4, 5), total=["Total", "", "", "", "", fmt(bad["dv"].sum(), 0)])]
        for grp in INV_GROUPS[:-1]:
            g = df[df["grp"] == grp]
            if g.empty:
                continue
            out.append(p(grp, "h"))
            for cat, x in g.groupby("category", sort=False):
                if g["category"].nunique() > 1:
                    out.append(p(cat, "b"))
                out.append(table(["Item", "Unit", "System", "Counted", "Unit cost", "Value"], [[r["name"] + (f", {r['detail']}" if r["detail"] else ""), r["unit"], q(r["system"]), q(r["counted"]), fmt(r["cost"], 2 if r["cost"] >= 1 or not r["cost"] else 4), fmt(r["value"], 0)] for r in x.to_dict("records")], [4.2, 1, 1.5, 1.5, 1.6, 1.5], nums=(2, 3, 4, 5), total=["Total", "", "", "", "", fmt(x["value"].sum(), 0)]))
        return out
    return _pdf("Inventory report", f"Generated {now():%Y-%m-%d %H:%M}", build, confidential=True)


def inv_sheet(df, c):
    """Folha em branco para andar pelo depósito com uma caneta. Não mostra o número do sistema."""
    def build(p, table, Spacer, Image, W, mm):
        out = [p("Count sheet", "t"), p(f"{day(c['count_date'])}. Write what you see. Compare with the system afterwards.", "g")]
        for grp in INV_GROUPS:
            g = df[df["grp"] == grp]
            for cat, x in g.groupby("category", sort=False):
                out += [p(f"{grp}: {cat}" if g["category"].nunique() > 1 or grp != cat else grp, "h"), table(["Item", "Unit", "Counted", "Notes"], [[r["name"] + (f", {r['detail']}" if r["detail"] else ""), r["unit"], "", ""] for r in x.to_dict("records")], [5, 1, 2, 3])]
        return out
    return _pdf("Count sheet", f"Generated {now():%Y-%m-%d %H:%M}", build)


def inv_xlsx(df, c):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb, (state, when) = Workbook(), inv_head(c)

    def sheet(ws, head, rows, widths, formats, names, top=1):
        for j, (h_, w) in enumerate(zip(head, widths), 1):
            x = ws.cell(top, j, h_)
            x.font, x.fill, x.alignment = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="17494D"), Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(j)].width = w
        for i, r in enumerate(rows, top + 1):
            for j, v in enumerate(r, 1):
                v = None if isinstance(v, float) and v != v else v
                x = ws.cell(i, j, v)
                if isinstance(v, str) and j <= names:
                    x.data_type = "s"  # nome que começa com "=" não vira fórmula
                if formats[j - 1]:
                    x.number_format = formats[j - 1]
        ws.freeze_panes = ws.cell(top + 1, 1)
    n0, n2, it, m = "#,##0", "#,##0.00", wb.create_sheet("Items"), len(df) + 1
    rows = []
    for i, r in enumerate(df.to_dict("records"), 2):
        rows.append([r["grp"], r["category"], r["name"], r["detail"], r["unit"], r["system"], r["counted"], f'=IF(G{i}="",F{i},G{i})', f'=IF(G{i}="",0,G{i}-F{i})', r["cost"], f"=MAX(F{i},0)*J{i}", f"=MAX(H{i},0)*J{i}", f"=L{i}-K{i}"])
    sheet(it, ["Group", "Category or place", "Item", "Details", "Unit", "System", "Counted", "Inventory", "Difference", f"Unit cost, {CUR}", f"System value, {CUR}", f"Inventory value, {CUR}", f"Difference, {CUR}"], rows, [16, 24, 32, 34, 8, 12, 12, 12, 12, 13, 15, 16, 14], [None] * 5 + ["#,##0.##"] * 4 + ["#,##0.00##", n0, n0, n0], 5)
    it.auto_filter.ref = f"A1:M{m}"
    ws = wb.active
    ws.title = "Summary"
    ws["A1"], ws["A2"] = f"Inventory, {day(when)}", f"{state}. Values in {CUR}, at cost."
    ws["A1"].font = Font(bold=True, size=14)
    rows = [[g, f"=COUNTIF(Items!A$2:A${m},A{i})", f'=COUNTIFS(Items!A$2:A${m},A{i},Items!G$2:G${m},"<>")', *[f"=SUMIF(Items!$A$2:$A${m},$A{i},Items!{col}$2:{col}${m})" for col in "KLM"]] for i, g in enumerate(INV_GROUPS, 5)]
    sheet(ws, ["", "Items", "Counted", f"System, {CUR}", f"Inventory, {CUR}", f"Difference, {CUR}"], rows, [24, 10, 10, 16, 16, 16], [None, n0, n0, n0, n0, n0], 1, 4)
    end = 5 + len(INV_GROUPS)
    ws[f"A{end}"] = "Total"
    for col in "BCDEF":
        ws[f"{col}{end}"], ws[f"{col}{end}"].number_format = f"=SUM({col}5:{col}{end - 1})", n0
    for col in "ABCDEF":
        ws[f"{col}{end}"].font = Font(bold=True)
    tk = df[df["grp"] == "Beer in tanks"].to_dict("records")
    tw = wb.create_sheet("Beer in tanks")
    sheet(tw, ["Place", "Tank", "Batch", "System, L", "Counted, L", "Inventory, L", f"{CUR} per L", f"Value, {CUR}"], [[r["place"], r["name"], r["detail"], r["system"], r["counted"], f'=IF(E{i}="",D{i},E{i})', r["cost"], f"=F{i}*G{i}"] for i, r in enumerate(tk, 2)], [30, 14, 40, 12, 12, 12, 12, 14], [None, None, None, n0, n0, n0, n2, n0], 3)
    if tk:
        k = len(tk) + 2
        tw[f"A{k}"], tw[f"F{k}"], tw[f"H{k}"] = "Total", f"=SUM(F2:F{k - 1})", f"=SUM(H2:H{k - 1})"
        for col in "AFH":
            tw[f"{col}{k}"].font, tw[f"{col}{k}"].number_format = Font(bold=True), n0
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------- Tela ----------
def page_inventory():
    need("inventory_counts", "inventory_count_items", "ingredients", "production_batches", "production_events", "production_consumptions", "recipes", "recipe_items", "serving_tanks", "equipment", "breweries")
    title("Inventory", "Count what is there, compare it with the system, and close it with a report.")
    sec = sections("inv_sec", ["Count", "Reports"])
    {"Count": inv_count, "Reports": inv_reports}[sec]()


def inv_metrics(df):
    s = inv_summary(df).set_index("grp")["value"]
    c = st.columns(len(INV_GROUPS) + 1)
    for x, g in zip(c, INV_GROUPS):
        x.metric(g, money(s[g]), help="Liters in the tanks at the material cost of each batch" if g == "Beer in tanks" else None)
    c[-1].metric("Total", money(s.sum()))


def inv_files(df, c, key):
    """Botões do relatório em PDF e Excel."""
    when = day(inv_head(c)[1])
    k = f"inv_f_{key}"
    with st.container(horizontal=True):
        if st.button("Prepare report", key=f"{k}_go", icon=":material/description:"):
            with st.spinner("Building the report"):
                st.session_state[k] = (inv_pdf(df, c), inv_xlsx(df, c))
        if k in st.session_state:
            st.download_button("Download PDF", st.session_state[k][0], f"inventory_{when}.pdf", "application/pdf", key=f"{k}_p", type="primary")
            st.download_button("Download Excel", st.session_state[k][1], f"inventory_{when}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{k}_x")


def inv_tables(df):
    bad = df[df["diff"].abs() > 1e-9].sort_values("dv", key=abs, ascending=False)
    h("Differences")
    if not df["counted"].notna().any():
        st.caption("Nothing counted yet.")
        return
    table(bad, {"name": ("Item", "t"), "grp": ("Group", "t"), "unit": ("Unit", "t"), "system": ("System", "n1"), "counted": ("Counted", "n1"), "diff": ("Difference", "n1"), "dv": (f"Value, {CUR}", "n0")}, empty="What was counted matches the system.")


def stamp(df):
    """Muda quando qualquer número muda, para não baixar um relatório velho."""
    return f"{len(df)}_{abs(hash((tuple(df['key']), tuple(df['system'].round(4)), tuple(df['counted'].fillna(-1).round(4)), tuple(df['cost'].round(4)))))}"


def inv_count():
    c = open_count()
    if c is None:
        df = count_rows()
        h("In the system now")
        inv_metrics(df)
        inv_files(df, None, stamp(df))
        h("Start a physical count")
        if locked("count the inventory"):
            return
        st.write("The stock only changes when you close the count. You can stop and continue later, also on the phone.")
        x = st.columns([1, 3], vertical_alignment="bottom")
        d = x[0].date_input("Date of the count", today(), max_value=today(), key="inv_d")
        n = x[1].text_input("Notes", key="inv_n")
        if st.button("Start count", type="primary", key="inv_start"):
            def start():
                with tx() as t:
                    if t.rows("SELECT 1 FROM inventory_counts WHERE status = 'Draft'"):
                        raise UserError("There is already an open count. Reload the page.")
                    return t.insert("inventory_counts", {"count_date": d, "status": "Draft", "notes": n, "created_by": t.user})
            act(start, "Count started.")
        return
    count_form(c)


def count_changed(cid, key, base):
    """Grava cada célula assim que ela muda."""
    try:
        rows, done = {int(i): x for i, x in st.session_state[key]["edited_rows"].items()}, st.session_state[f"{key}_done"]
        for i in {*rows, *done}:
            was = num(base[i]["counted"], None)
            new = num(rows.get(i, {}).get("counted", was), None)  # sem edição, a célula voltou ao valor inicial
            if done.get(i, was) != new:
                save_count(cid, base[i], new)
                done[i] = new
        st.session_state.pop("inv_err", None)
    except UserError as e:
        st.session_state["inv_err"] = str(e)
    except Exception as e:
        log.exception("count failed")
        st.session_state["inv_err"] = f"The last number was not saved: {str(getattr(e, 'orig', e)).splitlines()[0][:200]}"


@st.fragment
def count_form(c):
    cid = c["id_count"]
    df = count_rows(cid)
    done = int(df["counted"].notna().sum())
    st.write(f"**Count of {day(c['count_date'])}**, started by {c['created_by'] or 'unknown'}." + (f" {c['notes']}" if c["notes"] else ""))
    st.progress(done / len(df) if len(df) else 0.0, f"{done} of {len(df)} items counted")
    if can_write():
        s = inv_summary(df).set_index("grp")
        x = st.columns([3, 1.4], vertical_alignment="bottom")
        with x[0]:
            g = st.segmented_control("What are you counting?", INV_GROUPS, default=INV_GROUPS[0], required=True, key="inv_g", format_func=lambda v: f"{v} ({int(s.loc[v, 'c'])}/{int(s.loc[v, 'n'])})")
        q = x[1].text_input("Search", key="inv_q", placeholder="Item or category")
        with st.container(horizontal=True):
            left = st.toggle("Only what is left to count", key="inv_left")
            blind = st.toggle("Hide the system numbers", key="inv_blind", help="So the number in the system doesn't influence the count")
        key = f"inv_ed_{cid}_{g}_{norm(q)}_{left}_{blind}"
        if key not in st.session_state:  # a tabela fica parada enquanto se digita; só muda ao trocar o filtro
            v = df[df["grp"] == g]
            if q:
                v = v[(v["name"] + " " + v["detail"] + " " + v["category"]).str.contains(q.strip(), case=False, regex=False)]
            if left:
                v = v[v["counted"].isna()]
            st.session_state[f"{key}_base"], st.session_state[f"{key}_done"] = v.reset_index(drop=True), {}
        v = st.session_state[f"{key}_base"]
        if v.empty:
            st.caption("Nothing to count here.")
        else:
            N, X = st.column_config.NumberColumn, st.column_config.TextColumn
            show = ["name", "detail", "category", *([] if blind else ["system"]), "counted", "unit"]
            st.data_editor(v[show], key=key, hide_index=True, placeholder="", width="stretch", height=min(38 + 35 * len(v), 560), disabled=[k for k in show if k != "counted"], on_change=count_changed, args=(cid, key, v.to_dict("records")),
                           column_config={"name": X("Tank" if g == "Beer in tanks" else "Item"), "detail": X("Batch" if g == "Beer in tanks" else "Maker"), "category": X("Place" if g == "Beer in tanks" else "Category"), "system": N("System", format="%.2f"), "counted": N("Counted", min_value=0.0, format="%.2f", help="Type the number. Delete it to mark as not counted"), "unit": X("Unit")})
            st.caption("Each number is saved as you type it. If there is none left, type 0: an empty cell means not counted.")
        if st.session_state.get("inv_err"):
            st.error(st.session_state["inv_err"], icon=":material/error:")
    else:
        locked("count")
    gone = gone_items(cid)
    if len(gone):
        st.warning("These changed after they were counted, so the count no longer applies: " + ", ".join(f"{r['name']} ({r['detail']})" if r["detail"] else r["name"] for r in gone.to_dict("records")) + ".")
        if can_write() and st.button("Remove these counts", key="inv_gone"):
            def rm():
                with tx() as t:
                    for i in gone["id_count_item"]:
                        t.delete("inventory_count_items", i)
            act(rm, "Counts removed.")
    if can_write() and st.session_state.get("inv_blind"):
        st.caption("Differences are hidden while the system numbers are hidden.")
    else:
        inv_tables(df)
    h("Inventory with this count")
    inv_metrics(df)
    d = df["dv"].sum()
    if abs(d) > 0.5:
        st.write(f"That is **{money(abs(d))} {'more' if d > 0 else 'less'}** than the system has.")
    inv_files(df, c, f"{cid}_{stamp(df)}")
    if not can_write():
        return
    with st.container(horizontal=True):
        miss, chg = len(df) - done, int((df["diff"].abs() > 1e-9).sum())
        if confirm("Close the count", f"This corrects {plural(chg, 'item')} in the system to what you counted, and saves the report. " + (f"{plural(miss, 'item')} not counted will keep the system number. " if miss else "") + "It can't be reopened.", "inv_close", "Correct the stock and close", icon=":material/check:", type="primary", disabled=not done or len(gone) > 0):
            act(lambda: close_count(cid), lambda n: f"Count closed. {plural(n, 'item')} corrected.", lambda _: st.session_state.update(_goto_inv=cid))
        k = f"inv_sh_{cid}"
        if st.button("Prepare count sheet", key=f"{k}_go", icon=":material/print:", help="A printed list with an empty column, to fill in by hand"):
            st.session_state[k] = inv_sheet(df, c)
        if k in st.session_state:
            st.download_button("Download count sheet", st.session_state[k], f"count_sheet_{day(c['count_date'])}.pdf", "application/pdf", key=f"{k}_d")
        if confirm("Discard the count", "This deletes the numbers of this count. The stock doesn't change.", "inv_discard", "Discard it", icon=":material/delete:"):
            def drop():
                with tx() as t:
                    if txt(t.get("inventory_counts", cid).get("status")) != "Draft":
                        raise UserError("This count is already closed.")
                    t.delete_where("inventory_count_items", "count_id", cid)
                    t.delete("inventory_counts", cid)
            act(drop, "Count discarded.")


def inv_reports():
    c = T("inventory_counts")
    c = c[c["status"] == "Closed"].iloc[::-1].sort_values("count_date", ascending=False, kind="stable")
    if c.empty:
        st.info("Closed counts appear here, with their reports.")
        return
    by = {r["id_count"]: r for r in c.to_dict("records")}
    i = pick("Count", by, "inv_sel", lambda x: f"{day(by[x]['count_date'])}, #{x}" + (f", {by[x]['notes']}" if by[x]["notes"] else ""))
    df = count_rows(i)
    st.caption(f"{inv_head(by[i])[0]}. {int(df['counted'].notna().sum())} of {len(df)} items counted.")
    inv_files(df, by[i], i)
    inv_metrics(df)
    inv_tables(df)
    h("Beer in tanks")
    tk = df[df["grp"] == "Beer in tanks"]
    table(tk, {"place": ("Place", "t"), "name": ("Tank", "t"), "detail": ("Batch", "t"), "system": ("System, L", "n0"), "counted": ("Counted, L", "n0"), "cost": (f"{CUR} per L", "n2"), "value": (f"Value, {CUR}", "n0")}, empty="No beer in the tanks.")
    if len(tk):
        st.write(f"**{fmt(tk['final'].sum(), 0)} L** in tanks, worth **{money(tk['value'].sum())}**.")
    with st.expander("All items"):
        table(df, {"grp": ("Group", "t"), "category": ("Category", "t"), "name": ("Item", "t"), "unit": ("Unit", "t"), "system": ("System", "n1"), "counted": ("Counted", "n1"), "cost": ("Unit cost", "n2"), "value": (f"Value, {CUR}", "n0")})


# =====================================================================
# Início
# =====================================================================
def guard(fn):
    """Um erro numa página mostra uma mensagem útil, sem derrubar o app."""
    def run():
        try:
            fn()
        except Exception as e:
            ref = uuid.uuid4().hex[:6]
            log.exception("page error %s", ref)
            st.error(f"This page could not be shown (reference {ref}). The data is safe. Reload it; if it happens again, send this reference.", icon=":material/error:")
            if st.button("Reload data", key="err_reload"):
                db().bump(SCHEMA)
                st.rerun()
            if is_admin():
                with st.expander("Technical details"):
                    st.exception(e)
    run.__name__ = fn.__name__
    return run


PAGES = {
    "dashboard": st.Page(guard(page_dashboard), title="Cellar", icon=":material/propane_tank:", url_path="cellar", default=True),
    "planning": st.Page(guard(page_planning), title="Planning", icon=":material/view_timeline:", url_path="planning"),
    "inventory": st.Page(guard(page_inventory), title="Inventory", icon=":material/inventory:", url_path="inventory"),
    "trace": st.Page(guard(page_trace), title="Traceability", icon=":material/account_tree:", url_path="traceability"),
    "production": st.Page(guard(page_production), title="Production", icon=":material/manufacturing:", url_path="production"),
    "recipes": st.Page(guard(page_recipes), title="Recipes", icon=":material/menu_book:", url_path="recipes"),
    "calendar": st.Page(guard(page_calendar), title="Calendar", icon=":material/calendar_month:", url_path="calendar"),
    "ingredients": st.Page(guard(page_ingredients), title="Ingredients", icon=":material/grass:", url_path="ingredients"),
    "purchases": st.Page(guard(page_purchases), title="Purchases", icon=":material/shopping_cart:", url_path="purchases"),
    "products": st.Page(guard(page_products), title="Products", icon=":material/package_2:", url_path="products"),
    "orders": st.Page(guard(page_orders), title="Orders", icon=":material/local_shipping:", url_path="orders"),
    "analytics": st.Page(guard(page_analytics), title="Analytics", icon=":material/monitoring:", url_path="analytics"),
    "equipment": st.Page(guard(page_equipment), title="Equipment", icon=":material/build:", url_path="equipment"),
    "backup": st.Page(guard(page_backup), title="Backup", icon=":material/backup:", url_path="backup"),
}


def login_form(key):
    with st.form(key, border=False):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            e = try_login(u, p)
            if e:
                st.error(e)
            else:
                st.rerun()


def session_box():
    s = st.session_state
    if s.get("logged_in"):
        st.caption(f"Signed in as {s.get('auth_name')}")
        if is_admin() and not flag("READ_ONLY"):
            # chave própria: o valor sobrevive a qualquer troca de página
            ro = st.toggle("Read-only mode", s.get("visualization_mode", False), key="ro_toggle", help="Hides every button that changes data")
            if ro != s.get("visualization_mode"):
                s["visualization_mode"] = ro
                st.rerun()
        if st.button("Sign out", icon=":material/logout:"):
            for k in list(s.keys()):
                del s[k]
            st.rerun()
    elif auth_users():
        with st.popover("Sign in", icon=":material/login:", width="stretch"):
            login_form("login")
        st.caption("You are viewing as a guest.")
    else:
        st.caption("Read-only: no admin is configured. Set ADMIN_USER and ADMIN_PASSWORD_HASH.")


def main():
    apply_theme()
    s = st.session_state
    # destinos pedidos por uma ação do ciclo anterior (antes de os widgets existirem)
    if "_goto_batch" in s:
        s.update(prod_sec="Batches", batch_sel=s.pop("_goto_batch"))
    if "_goto_fin" in s:
        s.update(prod_sec="Finished", fin_sel=s.pop("_goto_fin"), fin_q="")
    if "_goto_as" in s:
        s.update(prod_sec="Serving", as_b=s.pop("_goto_as"))
    if "_goto_sv" in s:
        s.update(prod_sec="Serving", sv_sel=s.pop("_goto_sv"))
    if "_goto_inv" in s:
        s.update(inv_sec="Reports", inv_sel=s.pop("_goto_inv"))
    if "_goto_new" in s:
        s.update(prod_sec="New batch", nb_recipe=s.pop("_goto_new"))
    for a, b in (("_goto_rec", "rec_sec"), ("_rec_sel", "rec_sel"), ("_goto_ord", "ord_sec"), ("_po_sup", "po_sup")):
        if a in s:
            s[b] = s.pop(a)
    for m, i in s.pop("_flash", []):
        st.toast(m, icon=i, duration="long")
    logo = logo_path()
    if flag("REQUIRE_LOGIN") and not s.get("logged_in"):
        st.navigation([st.Page(lambda: None, title="Sign in")], position="hidden")
        _, c, _ = st.columns([1, 1.2, 1])
        with c:
            if logo:
                st.image(logo, width=120)
            title("Schous Brewery Manager")
            if auth_users():
                login_form("gate")
            else:
                st.error("No user is configured. Set ADMIN_USER and ADMIN_PASSWORD_HASH on the server.")
        return
    nav = st.navigation({"Brewing": [PAGES[k] for k in ("dashboard", "planning", "production", "recipes", "calendar")], "Stock": [PAGES[k] for k in ("ingredients", "purchases", "products", "inventory", "trace")],
                         "Business": [PAGES[k] for k in ("orders", "analytics")], "Setup": [PAGES[k] for k in ("equipment", "backup")]}, expanded=True)
    with st.sidebar:
        if logo:
            st.image(logo, width=120)
        session_box()
        theme_button()
    try:
        db()
    except Exception as e:
        log.exception("database unavailable")
        st.error("The database is not answering. Check DATABASE_URL, and if you use Neon, check whether the monthly compute limit was reached.", icon=":material/cloud_off:")
        if is_admin():
            st.caption(str(getattr(e, "orig", e)).splitlines()[0][:300])
        st.button("Try again")
        return
    nav.run()


main()
