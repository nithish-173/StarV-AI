CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    customer_code TEXT NOT NULL,
    currency_code TEXT NOT NULL DEFAULT 'USD',
    issued_utc TEXT NOT NULL,
    status_code TEXT NOT NULL CHECK (status_code IN ('DRAFT', 'ISSUED', 'PAID', 'VOID'))
);

CREATE TABLE invoice_lines (
    line_id INTEGER PRIMARY KEY,
    invoice_id INTEGER NOT NULL REFERENCES invoices(invoice_id) ON DELETE CASCADE,
    sku_code TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
    tax_bps INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX idx_invoices_customer_status ON invoices(customer_code, status_code);
CREATE INDEX idx_lines_invoice ON invoice_lines(invoice_id);

WITH line_totals AS (
    SELECT invoice_id,
           SUM(quantity * unit_price_cents) AS subtotal_cents,
           SUM((quantity * unit_price_cents * tax_bps) / 10000) AS tax_cents
    FROM invoice_lines
    GROUP BY invoice_id
)
SELECT i.invoice_id,
       i.customer_code,
       i.currency_code,
       COALESCE(lt.subtotal_cents, 0) AS subtotal_cents,
       COALESCE(lt.tax_cents, 0) AS tax_cents,
       COALESCE(lt.subtotal_cents, 0) + COALESCE(lt.tax_cents, 0) AS grand_total_cents
FROM invoices AS i
LEFT JOIN line_totals AS lt ON lt.invoice_id = i.invoice_id
WHERE i.status_code IN ('ISSUED', 'PAID')
ORDER BY grand_total_cents DESC;

SELECT i.customer_code,
       COUNT(DISTINCT i.invoice_id) AS invoice_count,
       SUM(l.quantity) AS total_units
FROM invoices AS i
JOIN invoice_lines AS l ON l.invoice_id = i.invoice_id
WHERE i.status_code <> 'VOID'
GROUP BY i.customer_code
HAVING COUNT(DISTINCT i.invoice_id) >= 2;
