"""Portable review bundles that retain originals and independently replayable results."""

from __future__ import annotations

from collections import Counter

from .contracts import (array_of, canonical, digest, integer, json_object,
                        object_of, require, text)
from .native import open_acquisition, read_zip, write_zip
from .store import checked_hash, checked_identifier


FORMAT = 'nematicweave-evidence-1'
REVIEW_LIMIT = 100 * 1024 * 1024
MAX_ORIGINALS = 42
MAX_FINDINGS = 250
MAX_BUNDLE_FILES = 160


def included_findings(store, requested):
    ids = array_of(requested, 'Finding selection for export', 0, MAX_FINDINGS)
    id_set = {checked_identifier(item, 'finding') for item in ids}
    require(len(id_set) == len(ids), 'Select each saved finding only once.')
    return [store.finding(key) for key in sorted(id_set)]


def make_bundle(store, findings, extras):
    findings = included_findings(store, findings)
    extras = array_of(extras, 'Additional native captures', 0, MAX_ORIGINALS)
    sources = sorted({source for finding in findings for source in finding['source_ids']} |
                     {checked_identifier(addition, 'nw') for addition in extras})
    require(1 <= len(sources) <= MAX_ORIGINALS, 'Select saved findings or actual original captures for the bundle.')
    manifest = {'rule_version': FORMAT, 'acquisitions': [], 'findings': [], 'native_files': {}}
    files = {}
    for identity in sources:
        source = store.row_for_capture(identity)
        filename = 'originals/' + identity + '.zip'
        payload = store.get_blob(source['sha256'])
        files[filename] = payload
        manifest['acquisitions'].append({'native_id': identity, 'original_sha256': source['sha256'],
                                         'native_members_file': filename, 'original_archive_bytes': len(payload)})
    for data in findings:
        key = data['id']
        item_path = 'saved/' + key + '.json'
        files[item_path] = canonical(data)
        preview = None
        if data['image_sha256']:
            preview = 'image/' + key + '.png'
            files[preview] = store.get_blob(data['image_sha256'])
        manifest['findings'].append({'finding': key, 'result_file': item_path, 'result_image': preview,
                                     'replay_sha256': data['replay_hash'], 'original_ids': data['source_ids']})
    manifest['native_files'] = {name: {'sha256': digest(value), 'bytes': len(value)} for name, value in sorted(files.items())}
    files['exchange.json'] = canonical(manifest)
    require(len(files) <= MAX_BUNDLE_FILES, 'Choose fewer findings for a portable review.', 413)
    require(sum(len(value) for value in files.values()) <= REVIEW_LIMIT, 'The evidence set exceeds the portable review limit.', 413)
    return write_zip(files)


def check_inventory(data, manifest):
    expected = object_of(manifest.get('native_files'), 'Evidence inventory')
    require(set(expected) == set(data) - {'exchange.json'}, 'The exchange has unlisted or missing data.')
    missing = []
    for key, value in expected.items():
        row = object_of(value, 'Evidence byte metadata')
        hashed = checked_hash(row.get('sha256'))
        size = integer(row.get('bytes'), 'Evidence member size', 0, REVIEW_LIMIT)
        if len(data[key]) != size or digest(data[key]) != hashed:
            missing.append(key)
    require(not missing, 'These portable evidence members failed validation: ' + ', '.join(missing))


def verify_captures(data, manifest):
    native = []
    for raw in array_of(manifest.get('acquisitions'), 'Captured originals', 1, MAX_ORIGINALS):
        row = object_of(raw, 'Captured microscope original metadata')
        source = checked_identifier(row.get('native_id'), 'nw')
        path = 'originals/' + source + '.zip'
        require(row['native_members_file'] == path and path in data, 'A native source file does not match its archive identity.')
        item = open_acquisition(data[path])
        require(item.key == source and item.fingerprint == row['original_sha256'] and len(data[path]) == row['original_archive_bytes'],
                'An imported source failed its original archive check.')
        native.append((data[path], item))
    counts = Counter(item.key for _, item in native)
    require(counts and max(counts.values()) == 1, 'Do not repeat the same archive inside the portable review.')
    return native


def check_result_transfer(row, image, listing, native_ids):
    role = object_of(row, 'Saved result')
    identity = checked_identifier(role.get('id'), 'finding')
    source = checked_identifier(role.get('capture_id'), 'nw')
    ids = array_of(role.get('source_ids'), 'Original identities used in a saved finding', 1, MAX_ORIGINALS)
    require(source in ids and set(ids) <= native_ids and sorted(set(ids)) == ids, 'The primary or connected evidence has not been transferred.')
    require(ids == listing.get('original_ids'), 'The saved result and outer evidence list identify different original captures.')
    if image is not None:
        require(image.startswith(b'\x89PNG\r\n\x1a\n') and role.get('image_sha256') == digest(image),
                'The finding preview is malformed or different.')
    else:
        require(role.get('image_sha256') is None, 'This finding still needs its saved image.')
    conclusion = object_of(role.get('result'), 'Saved result body')
    require(digest(canonical(conclusion)) == listing.get('replay_sha256') == role.get('replay_hash'),
            'The saved result contents fail their reproducible result check.')
    recipe = object_of(role.get('recipe'), 'Recipe')
    label = text(role.get('label'), 'Finding label', 140)
    identity_check = 'finding-' + digest(canonical({'primary': source, 'sources': ids,
                                                    'recipe': recipe, 'data': role['replay_hash'],
                                                    'image': role['image_sha256'], 'label': label}))[:30]
    require(identity_check == identity, 'This finding does not have the authentic recipe and native-source identity.')
    return identity


def verify_findings(data, manifest, captures):
    found = []
    native_ids = {item.key for _, item in captures}
    for raw in array_of(manifest.get('findings'), 'Bundled findings', 0, MAX_FINDINGS):
        item = object_of(raw, 'Finding archive reference')
        key = checked_identifier(item.get('finding'), 'finding')
        path = 'saved/' + key + '.json'
        require(item['result_file'] == path and path in data, 'The manifest points to a missing result.')
        info = json_object(data[path], 'Finding')
        preview = item.get('result_image')
        if preview is not None:
            require(preview == 'image/' + key + '.png' and preview in data, 'The finding image reference differs from its native identity.')
        image = None if preview is None else data[preview]
        verified = check_result_transfer(info, image, item, native_ids)
        require(verified == key, 'A saved result certificate points to an unrelated result.')
        found.append((info, image))
    require(len({entry['id'] for entry, _ in found}) == len(found), 'The review bundle repeats a finding.')
    return found


def validate_portable(payload):
    data = read_zip(payload, REVIEW_LIMIT, MAX_BUNDLE_FILES)
    require('exchange.json' in data, 'This is not a NematicWeave portable review archive.')
    manifest = json_object(data['exchange.json'], 'Portable manifest')
    require(manifest.get('rule_version') == FORMAT, 'This microscope review format is not supported.')
    check_inventory(data, manifest)
    captures = verify_captures(data, manifest)
    entries = verify_findings(data, manifest, captures)
    return manifest, captures, entries


def portable_summary(payload):
    manifest, captures, entries = validate_portable(payload)
    return {'verified_review_sha256': digest(payload), 'native_source_count': len(captures), 'finding_count': len(entries),
            'verified_member_count': len(manifest['native_files']), 'captures': [item.public() for _, item in captures],
            'findings': [{'id': entry['id'], 'label': entry['label'], 'operation': entry['recipe'].get('operation'),
                          'original_source_ids': entry['source_ids']} for entry, _ in entries]}


def import_bundle(store, payload):
    manifest, captures, entries = validate_portable(payload)
    ids = store.import_review(captures, entries)
    return {'verified_review_sha256': digest(payload), 'recorded_originals': [item.key for _, item in captures],
            'recorded_findings': ids, 'original_count': len(captures), 'finding_count': len(ids)}
