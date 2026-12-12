CREATE TABLE warehouse_bins (
    bin_id INTEGER PRIMARY KEY,
    zone_code TEXT NOT NULL,
    aisle_num INTEGER NOT NULL,
    capacity_units INTEGER NOT NULL CHECK (capacity_units > 0)
);

CREATE TABLE inventory_batches (
    batch_id INTEGER PRIMARY KEY,
    sku_code TEXT NOT NULL,
    bin_id INTEGER NOT NULL REFERENCES warehouse_bins(bin_id),
    quantity_on_hand INTEGER NOT NULL CHECK (quantity_on_hand >= 0),
    received_date TEXT NOT NULL,
    expiry_date TEXT
);

CREATE TABLE stock_movements (
    movement_id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES inventory_batches(batch_id),
    movement_type TEXT NOT NULL CHECK (movement_type IN ('IN', 'OUT', 'ADJUST')),
    delta_units INTEGER NOT NULL,
    moved_at TEXT NOT NULL
);

SELECT w.zone_code,
       b.sku_code,
       SUM(b.quantity_on_hand) AS total_units,
       SUM(w.capacity_units) AS zone_capacity
FROM inventory_batches AS b
JOIN warehouse_bins AS w ON w.bin_id = b.bin_id
GROUP BY w.zone_code, b.sku_code
HAVING SUM(b.quantity_on_hand) > 0
ORDER BY w.zone_code ASC, total_units DESC;

WITH movement_totals AS (
    SELECT batch_id,
           SUM(CASE WHEN movement_type = 'IN' THEN delta_units ELSE 0 END) AS inbound_units,
           SUM(CASE WHEN movement_type = 'OUT' THEN delta_units ELSE 0 END) AS outbound_units
    FROM stock_movements
    GROUP BY batch_id
)
SELECT b.batch_id, b.sku_code, mt.inbound_units, mt.outbound_units
FROM inventory_batches AS b
JOIN movement_totals AS mt ON mt.batch_id = b.batch_id
WHERE mt.outbound_units > mt.inbound_units;
