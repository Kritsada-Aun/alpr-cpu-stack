CREATE TABLE IF NOT EXISTS plate_events (
    id BIGSERIAL PRIMARY KEY,
    camera_id VARCHAR(64) NOT NULL,
    track_id INTEGER,
    plate_text VARCHAR(32) NOT NULL,
    plate_province VARCHAR(64),
    configence REAL NOT NULL DEFAULT 0.0,
    vehicle_type VARCHAR(32) DEFAULT 'unknown',
    direction VARCHAR(16) DEFAULT 'unknown',
    snapshot_path TEXT,
    plate_crop_path TEXT,
    detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index เพื่อให้ API ค้นหาตามเวลา ทะเบียน และกล้องได้เร็ว
CREATE INDEX IF NOT EXISTS idx_plate_events_detected_at
    ON plate_events (detected_at DESC);

CREATE INDEX IF NOT EXISTS idx_plate_events_plate_text
    ON plate_events (plate_text);

CREATE INDEX IF NOT EXISTS idx_plate_events_camera_time
    ON plate_events (camera_id, detected_at DESC);

-- ตารางทะเบียนเป้าหมาย (Whitelist / Blacklist / VIP)
CREATE TABLE IF NOT EXISTS watchlist (
    id SERIAL PRIMARY KEY,
    plate_text VARCHAR(32) NOT NULL UNIQUE,
    list_type VARCHAR(24) NOT NULL DEFAULT 'whitelist',
    owner_name VARCHAR(128),
    note TEXT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_watchlist_plate_active
    ON watchlist (plate_text)
    WHERE is_active = TRUE;