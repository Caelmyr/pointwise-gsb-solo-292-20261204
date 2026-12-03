"""Local browser endpoints for original measurement, findings and verified exchange."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from . import __version__
from .contracts import EvidenceError, object_of, require
from .crops import make_native_region
from .documents import finding_csv, printable_result
from .exchange import import_bundle, make_bundle, portable_summary
from .native import fixture_bytes, fixture_catalog
from .numerical_export import continuous_common_native_points, quantitative_layers
from .operations import offered_operations, perform
from .polarimetry import fit_field
from .render import bytes_png, native_image
from .store import EvidenceStore


BODY_LIMIT=102*1024*1024
META_LIMIT=192*1024
STATIC=Path(__file__).resolve().parent.parent/'static'


def json_body():
    require(request.is_json,'This endpoint needs a JSON measurement request.',415)
    require(request.content_length is not None and request.content_length <= META_LIMIT,'The measurement request is too large.',413)
    body=request.get_json()
    return object_of(body,'Measurement request')


def original_upload(kind='archive'):
    entered=request.files.get(kind)
    require(entered is not None,'Choose an original microscope archive first.',400)
    payload=entered.read(BODY_LIMIT+1)
    require(len(payload) <= BODY_LIMIT,'The selected original archive is too large.',413)
    return payload


def as_download(data,label,kind):
    return send_file(BytesIO(data),mimetype=kind,as_attachment=True,download_name=label,max_age=0)


def create_app(folder=None):
    store=EvidenceStore(folder or os.environ.get('NEMATICWEAVE_DATA','./microscope-data'))
    app=Flask(__name__,static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=BODY_LIMIT,MAX_FORM_MEMORY_SIZE=768*1024,MAX_FORM_PARTS=20)

    @app.errorhandler(EvidenceError)
    def invalid_evidence(error):
        return jsonify({'error':str(error),'status':error.status}),error.status

    @app.errorhandler(HTTPException)
    def invalid_request(error):
        if request.path.startswith('/api/'):
            return jsonify({'error':error.description,'status':error.code}),error.code
        return error

    @app.after_request
    def security_headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['X-Frame-Options']='SAMEORIGIN'
        response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'self'"
        if request.path.startswith('/api/'):
            response.headers['Cache-Control']='no-store'
        return response

    @app.get('/')
    def home():
        return send_from_directory(STATIC,'index.html')

    @app.get('/static/<path:name>')
    def assets(name):
        return send_from_directory(STATIC,name)

    @app.get('/health')
    def health():
        return jsonify({'status':'ok','implementation':__version__,**store.health()})

    @app.get('/api/library')
    def library():
        return jsonify({'originals':store.list_captures(),'demos':fixture_catalog(),'normal_build':__version__})

    @app.post('/api/examples/<key>')
    def open_example(key):
        record,timestamp=store.import_original(fixture_bytes(key))
        return jsonify({'original':record.public(),'added_at':timestamp,'operations':offered_operations(record)})

    @app.post('/api/captures')
    def ingest_native():
        record,timestamp=store.import_original(original_upload())
        return jsonify({'original':record.public(),'added_at':timestamp,'operations':offered_operations(record)})

    @app.get('/api/captures/<source>')
    def native_detail(source):
        acquisition=store.capture(source)
        return jsonify({'original':acquisition.public(),'operations':offered_operations(acquisition),
                        'original_visual_names':sorted(set(acquisition.planes)|set(acquisition.covers)|set(acquisition.witness)),
                        'observed_notes':store.notes(source)})

    @app.get('/api/captures/<source>/original')
    def native_download(source):
        native=store.row_for_capture(source)
        data=store.get_blob(native['sha256'])
        return as_download(data,source+'.zip','application/zip')

    @app.get('/api/captures/<source>/files/<path:name>')
    def native_members(source,name):
        capture=store.capture(source)
        content=capture.bytes_of(name)
        suffix=Path(name).suffix.lower()
        mime={'.png':'image/png','.tiff':'image/tiff','.json':'application/json'}.get(suffix,'application/octet-stream')
        return as_download(content,Path(name).name,mime)

    @app.get('/api/captures/<source>/preview/<path:name>')
    def native_preview(source,name):
        capture=store.capture(source)
        calibration=request.args.get('calibrated')=='1'
        picture=native_image(capture,name,{'calibrate_preview':calibration})
        return send_file(BytesIO(bytes_png(picture)),mimetype='image/png',max_age=0)

    @app.post('/api/captures/<source>/measure')
    def measure_original(source):
        summary,picture,recipe=perform(store,source,json_body())
        return jsonify({'result':summary,'recipe':recipe,'sha256':store.result_fingerprint(summary),
                        'preview':'data:image/png;base64,'+b64encode(picture).decode('ascii')})

    @app.get('/api/captures/<source>/findings')
    def related_findings(source):
        store.row_for_capture(source)
        return jsonify({'findings':store.find_for_capture(source)})

    @app.get('/api/findings')
    def lookup_findings():
        return jsonify({'findings':store.find_for_capture()})

    @app.post('/api/captures/<source>/findings')
    def record_finding(source):
        payload=json_body()
        label=payload.get('label','Microscope finding')
        summary,picture,recipe=perform(store,source,payload.get('recipe'))
        actual=store.result_fingerprint(summary)
        expected=payload.get('expected_native_result_sha256')
        require(not expected or expected==actual,'The present source recipe differs from the preview being saved.',409)
        row=store.save_finding(source,recipe['related_capture_ids'],recipe,summary,label,picture)
        return jsonify({'finding':row})

    @app.get('/api/findings/<key>')
    def stored_finding(key):
        return jsonify({'finding':store.finding(key)})

    @app.get('/api/findings/<key>/replay')
    def replay_finding(key):
        finding=store.finding(key)
        measured,image,recipe=perform(store,finding['capture_id'],finding['recipe'])
        current=store.result_fingerprint(measured)
        return jsonify({'id':key,'current_sha256':current,'recorded_sha256':finding['replay_hash'],
                        'exact_replay':current==finding['replay_hash'],'current_result':measured,
                        'original_recipe':recipe})

    @app.get('/api/findings/<key>/preview')
    def saved_preview(key):
        finding=store.finding(key)
        require(finding['image_sha256'],'This finding does not carry a recorded preview.',404)
        image=store.get_blob(finding['image_sha256'])
        return send_file(BytesIO(image),mimetype='image/png',max_age=0)

    @app.get('/api/findings/<key>/csv')
    def result_table(key):
        receipt=store.finding(key)
        chart,content=finding_csv(receipt,request.args.get('table'))
        return as_download(content,key+'-'+chart+'.csv','text/csv')

    @app.get('/api/findings/<key>/report')
    def printer_summary(key):
        receipt=store.finding(key)
        image=store.get_blob(receipt['image_sha256']) if receipt['image_sha256'] else None
        data=printable_result(receipt,image)
        return as_download(data,key+'.pdf','application/pdf')

    @app.post('/api/exchange/export')
    def exporter():
        entered=json_body()
        content=make_bundle(store,entered.get('finding_ids',[]),entered.get('capture_ids',[]))
        return as_download(content,'NematicWeave-evidence.zip','application/zip')

    @app.get('/api/findings/<key>/exchange')
    def export_one_finding(key):
        content=make_bundle(store,[key],[])
        return as_download(content,key+'.zip','application/zip')

    @app.post('/api/exchange/preview')
    def preview_exchange():
        return jsonify(portable_summary(original_upload()))

    @app.post('/api/exchange/import')
    def importer():
        return jsonify(import_bundle(store,original_upload()))

    @app.post('/api/captures/<source>/notes')
    def recorded_note(source):
        body=json_body()
        return jsonify({'id':store.add_note(source,body.get('label'),object_of(body.get('evidence'),'Original observation'))})

    @app.post('/api/captures/<source>/crop')
    def raw_native_crop(source):
        candidate=store.capture(source)
        settings=json_body()
        bundle,review=make_native_region(candidate,settings)
        if settings.get('retain_as_original') is True:
            captured,saved_at=store.import_original(bundle)
            return jsonify({'actual_derived_original':captured.public(),'native_measurement':review,'archived_at':saved_at})
        return as_download(bundle,source+'-original-crop.zip','application/zip')

    @app.post('/api/captures/<source>/numeric-export')
    def export_numeric_originals(source):
        candidate=store.capture(source)
        controls=json_body()
        calculated,summary=quantitative_layers(candidate,controls)
        if controls.get('preview_only') is True:
            return jsonify(summary)
        return as_download(calculated,source+'-quantitative-grid.zip','application/zip')

    @app.post('/api/captures/<source>/coordinate-change-export')
    def export_coordinate_difference(source):
        controls=json_body()
        first=fit_field(store.capture(source),controls)
        return_identity=controls.get('independent_capture_id')
        require(return_identity!=source,'Choose a real separately acquired return.')
        current=fit_field(store.capture(return_identity),controls)
        zipped,actual=continuous_common_native_points(first,current,controls)
        if controls.get('preview_only') is True:
            return jsonify(actual)
        return as_download(zipped,source+'-true-coordinate-change.zip','application/zip')

    return app


def run():
    address=os.environ.get('NEMATICWEAVE_HOST','127.0.0.1')
    port=int(os.environ.get('NEMATICWEAVE_PORT','8080'))
    create_app().run(host=address,port=port,debug=False)


if __name__=='__main__':
    run()
