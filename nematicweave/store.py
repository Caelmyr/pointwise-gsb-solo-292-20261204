"""A durable, content-addressed catalog of imported native microscope evidence."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from .contracts import canonical, digest, require, text
from .native import open_acquisition


SCHEMA = '''
CREATE TABLE IF NOT EXISTS captures (
    id TEXT PRIMARY KEY,
    sha256 TEXT UNIQUE NOT NULL,
    metadata TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS findings (
    id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL REFERENCES captures(id),
    recipe TEXT NOT NULL,
    replay_hash TEXT NOT NULL,
    result TEXT NOT NULL,
    image_sha256 TEXT,
    created_at TEXT NOT NULL,
    label TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS finding_sources (
    finding_id TEXT NOT NULL REFERENCES findings(id),
    capture_id TEXT NOT NULL REFERENCES captures(id),
    PRIMARY KEY(finding_id, capture_id)
);
CREATE INDEX IF NOT EXISTS findings_by_capture ON findings(capture_id, created_at);
CREATE TABLE IF NOT EXISTS pose_notes (
    id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL REFERENCES captures(id),
    label TEXT NOT NULL,
    evidence TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_by_capture ON pose_notes(capture_id, created_at);
'''


MAX_CAPTURES = 140
MAX_FINDINGS = 2000
MAX_NOTES = 800
FINDING_IMAGE_LIMIT = 12 * 1024 * 1024


def utc_now():
    return datetime.now(UTC).isoformat(timespec='seconds')


def checked_hash(value):
    require(isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value), 'The original fingerprint is invalid.')
    return value


def checked_identifier(value, prefix):
    require(isinstance(value, str) and re.fullmatch(fr'{prefix}-[a-f0-9]{{24,36}}', value), 'The selected evidence identity is invalid.')
    return value


def packed(value):
    return canonical(value).decode('utf-8')


class EvidenceStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.blobs = self.directory / 'native-bytes'
        self.blobs.mkdir(exist_ok=True)
        self.database = self.directory / 'microscope.sqlite3'
        with self.database_connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def database_connection(self, *, write=False):
        db = sqlite3.connect(self.database, timeout=12, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            if write:
                db.execute('BEGIN IMMEDIATE')
            yield db
            if write:
                db.execute('COMMIT')
        except Exception:
            if db.in_transaction:
                db.execute('ROLLBACK')
            raise
        finally:
            db.close()

    def blob_path(self, hashed):
        key = checked_hash(hashed)
        return self.blobs / key[:2] / key

    def place_blob(self, payload):
        key = digest(payload)
        target = self.blob_path(key)
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            require(target.stat().st_size == len(payload), 'Stored evidence checksums do not agree.', 409)
            return key
        fd, name = tempfile.mkstemp(prefix='.microscope-stage-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            try:
                os.link(name, target)
            except FileExistsError:
                require(target.stat().st_size == len(payload), 'Stored evidence has a nonmatching size.', 409)
        finally:
            Path(name).unlink(missing_ok=True)
        return key

    def get_blob(self, hashed):
        path = self.blob_path(hashed)
        require(path.is_file(), 'The original bytes are not present in this library.', 404)
        payload = path.read_bytes()
        require(digest(payload) == hashed, 'The original bytes failed their evidence fingerprint.', 409)
        return payload

    def _capture_row(self, db, acquisition, timestamp):
        current = db.execute('SELECT * FROM captures WHERE id=?', (acquisition.key,)).fetchone()
        if current:
            require(current['sha256'] == acquisition.fingerprint, 'Native capture identity conflict.', 409)
            return dict(current)
        count = db.execute('SELECT count(*) FROM captures').fetchone()[0]
        require(count < MAX_CAPTURES, 'This workspace has reached the native capture quota.', 507)
        require(self.blob_path(acquisition.fingerprint).is_file(), 'Commit the native image first.', 409)
        data = packed(acquisition.public())
        db.execute('INSERT INTO captures(id, sha256, metadata, created_at) VALUES (?,?,?,?)',
                   (acquisition.key, acquisition.fingerprint, data, timestamp))
        return {'id': acquisition.key, 'sha256': acquisition.fingerprint, 'metadata': data, 'created_at': timestamp}

    def import_original(self, payload):
        acquisition = open_acquisition(payload)
        self.place_blob(payload)
        with self.database_connection(write=True) as db:
            row = self._capture_row(db, acquisition, utc_now())
        return acquisition, row['created_at']

    def row_for_capture(self, key):
        checked_identifier(key, 'nw')
        with self.database_connection() as db:
            row = db.execute('SELECT * FROM captures WHERE id=?', (key,)).fetchone()
        require(row is not None, 'The original was not found in this local library.', 404)
        return dict(row)

    def capture(self, key):
        row = self.row_for_capture(key)
        acquisition = open_acquisition(self.get_blob(row['sha256']))
        require(acquisition.key == key, 'The archived source and its original identifier do not agree.', 409)
        return acquisition

    def list_captures(self):
        with self.database_connection() as db:
            rows = db.execute('SELECT * FROM captures ORDER BY created_at DESC, id').fetchall()
        return [json.loads(row['metadata']) | {'created_at': row['created_at']} for row in rows]

    @staticmethod
    def result_fingerprint(result):
        return digest(canonical(result))

    def _finding_row(self, db, capture_id, source_ids, recipe, result, label, image, timestamp):
        label = text(label, 'Finding label', 140)
        revision = self.result_fingerprint(result)
        primary = checked_identifier(capture_id, 'nw')
        sources = sorted({checked_identifier(identity, 'nw') for identity in source_ids} | {primary})
        image_key = digest(image) if image else None
        identity = 'finding-' + digest(canonical({'primary': primary, 'sources': sources, 'recipe': recipe,
                                                   'data': revision, 'image': image_key, 'label': label}))[:30]
        found = db.execute('SELECT * FROM findings WHERE id=?', (identity,)).fetchone()
        if found:
            return self._unpack_finding(db, found)
        count = db.execute('SELECT count(*) FROM findings').fetchone()[0]
        require(count < MAX_FINDINGS, 'This workspace has reached the finding quota.', 507)
        present = {row[0] for row in db.execute('SELECT id FROM captures')}
        require(set(sources) <= present, 'The source set is no longer present.', 409)
        db.execute('INSERT INTO findings VALUES (?,?,?,?,?,?,?,?)',
                   (identity, primary, packed(recipe), revision, packed(result), image_key, timestamp, label))
        db.executemany('INSERT INTO finding_sources VALUES (?,?)', [(identity, source) for source in sources])
        output = db.execute('SELECT * FROM findings WHERE id=?', (identity,)).fetchone()
        return self._unpack_finding(db, output)

    def save_finding(self, capture_id, source_ids, recipe, result, label, image=None):
        if image:
            require(len(image) <= FINDING_IMAGE_LIMIT, 'The finding preview exceeds the retained image limit.', 413)
            self.place_blob(image)
        with self.database_connection(write=True) as db:
            return self._finding_row(db, capture_id, source_ids, recipe, result, label, image, utc_now())

    def _unpack_finding(self, db, data):
        row = dict(data)
        row['recipe'] = json.loads(row['recipe'])
        row['result'] = json.loads(row['result'])
        row['source_ids'] = [item[0] for item in db.execute('SELECT capture_id FROM finding_sources WHERE finding_id=? ORDER BY capture_id',
                                                          (row['id'],))]
        return row

    def finding(self, key):
        checked_identifier(key, 'finding')
        with self.database_connection() as db:
            data = db.execute('SELECT * FROM findings WHERE id=?', (key,)).fetchone()
            require(data is not None, 'The saved inspection could not be found.', 404)
            return self._unpack_finding(db, data)

    def find_for_capture(self, capture=None):
        with self.database_connection() as db:
            if capture:
                checked_identifier(capture, 'nw')
                records = db.execute('SELECT * FROM findings WHERE capture_id=? ORDER BY created_at DESC, id', (capture,)).fetchall()
            else:
                records = db.execute('SELECT * FROM findings ORDER BY created_at DESC, id').fetchall()
            display = [self._unpack_finding(db, row) for row in records]
        for row in display:
            row.pop('result')
        return display

    def health(self):
        with self.database_connection() as db:
            result = {'captures': db.execute('SELECT count(*) FROM captures').fetchone()[0],
                      'findings': db.execute('SELECT count(*) FROM findings').fetchone()[0],
                      'physical_notes': db.execute('SELECT count(*) FROM pose_notes').fetchone()[0]}
        return result

    def import_review(self, acquisitions, entries):
        for payload, item in acquisitions:
            require(digest(payload) == item.fingerprint, 'Original evidence hash changed during transfer.', 409)
            self.place_blob(payload)
        for record, image in entries:
            if image:
                require(record['image_sha256'] == digest(image), 'Review preview image has changed.', 409)
                self.place_blob(image)
        output = []
        with self.database_connection(write=True) as db:
            for _, acquisition in acquisitions:
                self._capture_row(db, acquisition, utc_now())
            for record, image in entries:
                recreated = self._finding_row(db, record['capture_id'], record['source_ids'], record['recipe'], record['result'],
                                              record['label'], image, record['created_at'])
                require(recreated['id'] == record['id'] and recreated['replay_hash'] == record['replay_hash'],
                        'Imported findings could not be reproduced with the same original provenance.', 409)
                output.append(recreated['id'])
        return output

    def add_note(self, source, label, evidence):
        label = text(label, 'Observation label', 140)
        checked_identifier(source, 'nw')
        key = 'note-' + digest(canonical({'capture': source, 'label': label, 'evidence': evidence}))[:27]
        with self.database_connection(write=True) as db:
            count = db.execute('SELECT count(*) FROM pose_notes').fetchone()[0]
            require(count < MAX_NOTES, 'This workspace has reached its native annotation quota.', 507)
            row = db.execute('SELECT id FROM captures WHERE id=?', (source,)).fetchone()
            require(row, 'The capture for this observation is missing.', 404)
            db.execute('INSERT OR IGNORE INTO pose_notes VALUES (?,?,?,?,?)', (key,source,label,packed(evidence),utc_now()))
        return key

    def notes(self, source):
        checked_identifier(source, 'nw')
        with self.database_connection() as db:
            rows = db.execute('SELECT * FROM pose_notes WHERE capture_id=? ORDER BY created_at, id', (source,)).fetchall()
        return [dict(row) | {'evidence': json.loads(row['evidence'])} for row in rows]
