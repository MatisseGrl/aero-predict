-- Identité, réglages et session. Les démonstrations n'acceptent aucun mot de passe.
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    company TEXT NOT NULL,
    name TEXT NOT NULL,
    operations TEXT NOT NULL,
    demo TEXT UNIQUE,
    salt BLOB,
    secret BLOB,
    settings TEXT NOT NULL,
    CHECK ((demo IS NOT NULL AND secret IS NULL AND salt IS NULL)
        OR (demo IS NULL AND secret IS NOT NULL AND salt IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS sessions (
    token BLOB PRIMARY KEY,
    owner INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS engines (
    owner INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    ref TEXT NOT NULL COLLATE NOCASE,
    serial TEXT NOT NULL COLLATE NOCASE,
    model TEXT NOT NULL,
    price REAL NOT NULL CHECK (price>0),
    metadata TEXT NOT NULL,
    PRIMARY KEY (owner,key),
    UNIQUE (owner,ref),
    UNIQUE (owner,serial),
    UNIQUE (owner,key,model)
);
-- Appareil complet uniquement, deux clés distinctes du même type moteur.
CREATE TABLE IF NOT EXISTS planes (
    owner INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    reg TEXT NOT NULL COLLATE NOCASE,
    type TEXT NOT NULL,
    model TEXT NOT NULL,
    lhs TEXT NOT NULL,
    rhs TEXT NOT NULL,
    CHECK (lhs<>rhs),
    PRIMARY KEY (owner,reg),
    FOREIGN KEY (owner,lhs,model) REFERENCES engines(owner,key,model),
    FOREIGN KEY (owner,rhs,model) REFERENCES engines(owner,key,model)
);
CREATE TRIGGER IF NOT EXISTS pair_insert BEFORE INSERT ON planes
WHEN EXISTS (SELECT 1 FROM planes WHERE owner=NEW.owner
             AND (lhs IN (NEW.lhs,NEW.rhs) OR rhs IN (NEW.lhs,NEW.rhs)))
BEGIN SELECT RAISE(ABORT,'pair_conflict'); END;
CREATE TRIGGER IF NOT EXISTS pair_update BEFORE UPDATE ON planes
WHEN EXISTS (SELECT 1 FROM planes WHERE owner=NEW.owner AND reg<>OLD.reg
             AND (lhs IN (NEW.lhs,NEW.rhs) OR rhs IN (NEW.lhs,NEW.rhs)))
BEGIN SELECT RAISE(ABORT,'pair_conflict'); END;
CREATE TABLE IF NOT EXISTS flights (
    owner INTEGER NOT NULL,
    number TEXT NOT NULL,
    reg TEXT NOT NULL,
    departure TEXT NOT NULL,
    arrival TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (owner,number),
    FOREIGN KEY (owner,reg) REFERENCES planes(owner,reg)
);
-- Fichier fourni et mesures décodées, indépendants du scénario simulé.
CREATE TABLE IF NOT EXISTS uploads (
    owner INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    digest TEXT NOT NULL,
    filename TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    content BLOB NOT NULL,
    PRIMARY KEY (owner,digest)
);
CREATE TABLE IF NOT EXISTS originals (
    owner INTEGER NOT NULL,
    key TEXT NOT NULL,
    digest TEXT NOT NULL,
    FOREIGN KEY (owner,digest) REFERENCES uploads(owner,digest),
    PRIMARY KEY (owner,key),
    FOREIGN KEY (owner,key) REFERENCES engines(owner,key) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS readings (
    owner INTEGER NOT NULL,
    key TEXT NOT NULL,
    cycle INTEGER NOT NULL CHECK (cycle>0),
    simulated INTEGER NOT NULL CHECK (simulated IN (0,1)),
    measures TEXT NOT NULL,
    PRIMARY KEY (owner,key,simulated,cycle),
    FOREIGN KEY (owner,key) REFERENCES engines(owner,key) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS predictions (
    owner INTEGER NOT NULL,
    key TEXT NOT NULL,
    cycle INTEGER NOT NULL,
    simulated INTEGER NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (owner,key,simulated,cycle),
    FOREIGN KEY (owner,key,simulated,cycle) REFERENCES readings(owner,key,simulated,cycle) ON DELETE CASCADE
);
-- Révisions (réparations) : le moteur repart en bonne santé au vol `cycle`.
-- Table additive : les anciennes bases la reçoivent par migration douce.
CREATE TABLE IF NOT EXISTS revisions (
    owner INTEGER NOT NULL,
    key TEXT NOT NULL,
    cycle INTEGER NOT NULL CHECK (cycle>0),
    day TEXT NOT NULL,
    PRIMARY KEY (owner,key,cycle),
    FOREIGN KEY (owner,key) REFERENCES engines(owner,key) ON DELETE CASCADE
);
-- Jour de flotte de chaque vol reçu après l'historique d'origine (retour dans le temps).
-- Table additive : les vols antérieurs sans ligne sont datés au premier jour de la flotte (clockStart) et conservés.
CREATE TABLE IF NOT EXISTS flight_days (
    owner INTEGER NOT NULL,
    key TEXT NOT NULL,
    cycle INTEGER NOT NULL CHECK (cycle>0),
    day TEXT NOT NULL,
    PRIMARY KEY (owner,key,cycle),
    FOREIGN KEY (owner,key) REFERENCES engines(owner,key) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS interventions (
    owner INTEGER NOT NULL,
    id TEXT NOT NULL,
    key TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (owner,id),
    FOREIGN KEY (owner,key) REFERENCES engines(owner,key) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    owner INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    created TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS account_events ON events(owner,id);
COMMIT;
