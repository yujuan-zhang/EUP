import gc
import os
import re
import secrets
import string
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta

from flask import (Blueprint, render_template, request, send_from_directory, flash, redirect,
                   url_for, current_app, session, jsonify, abort)

from backend_codes.ubi_count_predict import process_fasta

bp = Blueprint("upload", __name__, url_prefix="/")

ALLOWED_EXTENSIONS = {'faa', 'fasta', 'fa'}
MAX_FILE_SIZE = 2 * 1024 * 1024  # 2MB
MAX_SUBMISSIONS_PER_DAY = 5
submission_records = defaultdict(list)

# Result files are named <job id>_<kind>.<ext>; only such names are served.
SAFE_RESULT_NAME = re.compile(r'^[A-Za-z0-9]{10,40}_(ubi_site_data|features|image)_[0-9_]+\.(xlsx|png)$')


def client_ip():
    """Real visitor IP: Cloudflare Tunnel makes every request come from 127.0.0.1."""
    return request.headers.get('CF-Connecting-IP') or request.remote_addr


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_extraction_code(length=5):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))


def is_fasta_format(s):
    lines = [line.strip() for line in s.strip().splitlines() if line.strip()]
    if len(lines) < 2 or not lines[0].startswith('>'):
        return False
    return all(line.startswith('>') or line.isalpha() for line in lines)


def async_process_fasta(app, input_file, output_file, feature_file, image_file,
                        tokenizer, model, model_weights, extraction_code, params):
    status = app.config['PROCESSING_STATUS']
    with app.app_context():
        try:
            status[extraction_code]['status'] = 'processing'
            total_k_holder = {'value': 1}

            def update_progress(current_k_done, total_k):
                status[extraction_code]['progress'] = {'done': current_k_done, 'total': total_k}
                total_k_holder['value'] = total_k

            process_fasta(
                input_file, output_file, feature_file, image_file,
                tokenizer, model, model_weights, params,
                update_progress=update_progress,
                device_choose=app.config.get('EUP_DEVICE', 'auto'),
            )

            status[extraction_code] = {
                'status': 'completed',
                'output_file': os.path.basename(output_file),
                'feature_file': os.path.basename(feature_file),
                'image_file': os.path.basename(image_file),
                'progress': {'done': total_k_holder['value'], 'total': total_k_holder['value']},
            }
        except Exception as e:
            app.logger.exception(f"Error during fasta processing ({extraction_code}): {e}")
            status[extraction_code] = {'status': 'failed'}
        finally:
            try:
                os.remove(input_file)
            except OSError:
                pass
            gc.collect()


def start_job(sequence_text):
    """Write the input, queue the job and return its extraction code."""
    app = current_app._get_current_object()
    job_dir = app.config['JOB_DIR']
    extraction_code = generate_extraction_code(length=10)
    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M")

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.fasta') as f:
        f.write(sequence_text)
        input_file = f.name

    output_file = os.path.join(job_dir, f'{extraction_code}_ubi_site_data_{stamp}.xlsx')
    feature_file = os.path.join(job_dir, f'{extraction_code}_features_{stamp}.xlsx')
    image_file = os.path.join(job_dir, f'{extraction_code}_image_{stamp}.png')

    app.config['PROCESSING_STATUS'][extraction_code] = {
        'status': 'queued',
        'progress': {'done': 0, 'total': '?'},
    }
    app.job_executor.submit(
        async_process_fasta, app, input_file, output_file, feature_file, image_file,
        app.tokenizer, app.model, app.model_weights, extraction_code, app.params)
    return extraction_code


@bp.route("/upload", methods=['GET', 'POST'])
def upload():
    if request.method != 'POST':
        return render_template('upload.html')

    ip = client_ip()
    now = datetime.now()
    window = timedelta(hours=24)
    submission_records[ip] = [ts for ts in submission_records[ip] if now - ts < window]

    if len(submission_records[ip]) >= MAX_SUBMISSIONS_PER_DAY:
        flash('You have reached the maximum number of submissions allowed from your IP in 24 hours.')
        return redirect(url_for('upload.upload'))

    session.setdefault('submission_count', 0)
    if session['submission_count'] >= MAX_SUBMISSIONS_PER_DAY:
        flash('You have reached the maximum number of submissions allowed.')
        return redirect(url_for('upload.upload'))

    sequence = request.form.get('Message')
    if sequence:
        if not is_fasta_format(sequence):
            flash('The sequence is not in the correct FASTA format.')
            return redirect(url_for('upload.upload'))
        content = sequence
    else:
        file = request.files.get('file')
        if not (file and allowed_file(file.filename)):
            flash('Invalid file type! Please upload a fasta/faa/fa file.')
            return redirect(url_for('upload.upload'))
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        if size > MAX_FILE_SIZE:
            flash('File is too large! Please upload a file smaller than 2MB.')
            return redirect(url_for('upload.upload'))
        try:
            content = file.read().decode('utf-8')
        except UnicodeDecodeError:
            flash('The file is not in the correct FASTA format.')
            return redirect(url_for('upload.upload'))
        if not is_fasta_format(content):
            flash('The file is not in the correct FASTA format.')
            return redirect(url_for('upload.upload'))

    session['submission_count'] += 1
    submission_records[ip].append(now)

    extraction_code = start_job(content)
    return render_template('extraction_code.html', code=extraction_code)


@bp.route('/check_status', methods=['POST'])
def check_status():
    extraction_code = request.form.get('extraction_code')
    status_info = current_app.config['PROCESSING_STATUS'].get(extraction_code)

    if not status_info:
        flash('Invalid extraction code. Please try again.')
        return redirect(url_for('upload.upload'))

    if status_info['status'] in ('queued', 'processing'):
        flash('Your file is still being processed.')
        return redirect(url_for('upload.upload', code=extraction_code))

    if status_info['status'] == 'completed':
        return render_template('result.html',
                               output_filename=status_info['output_file'],
                               feature_filename=status_info['feature_file'],
                               image_filename=status_info['image_file'],
                               output_file=status_info['output_file'],
                               feature_file=status_info['feature_file'],
                               image_file=status_info['image_file'])

    if status_info['status'] == 'failed':
        flash("Processing failed. Please try again later.")
        return redirect(url_for('upload.upload'))

    flash("Unknown status.")
    return redirect(url_for('upload.upload'))


def _send_result(filename):
    if not SAFE_RESULT_NAME.match(filename):
        abort(404)
    return send_from_directory(current_app.config['JOB_DIR'], filename, as_attachment=True)


@bp.route('/upload/download_output/<filename>', methods=['GET'])
def download_output_file(filename):
    return _send_result(filename)


@bp.route('/upload/download_feature/<filename>', methods=['GET'])
def download_feature_file(filename):
    return _send_result(filename)


@bp.route('/upload/download_image/<filename>', methods=['GET'])
def download_image_file(filename):
    if not SAFE_RESULT_NAME.match(filename):
        abort(404)
    return send_from_directory(current_app.config['JOB_DIR'], filename)


@bp.route('/progress_api')
def progress_api():
    code = request.args.get('code')
    status_info = current_app.config['PROCESSING_STATUS'].get(code)
    if not status_info:
        return jsonify({'error': 'Invalid extraction code'}), 404

    progress = status_info.get('progress', {})
    if status_info['status'] in ('queued', 'processing'):
        return jsonify({
            'status': 'processing',
            'queued': status_info['status'] == 'queued',
            'done': progress.get('done', 0),
            'total': progress.get('total', '?'),
        })
    if status_info['status'] == 'completed':
        return jsonify({
            'status': 'completed',
            'done': progress.get('done', 0),
            'total': progress.get('total', 0),
            'ready': True,
        })
    if status_info['status'] == 'failed':
        return jsonify({'status': 'failed'})
    return jsonify({'status': 'unknown'})


@bp.route('/run_example_data', methods=['POST'])
def run_example_data():
    example_path = os.path.join(current_app.root_path, 'static', 'example data.fasta')
    if not os.path.exists(example_path):
        flash("Example data file not found.", "danger")
        return redirect(url_for('upload.upload'))

    with open(example_path, 'r') as f:
        sequence = f.read()
    if not is_fasta_format(sequence):
        flash("Example data is not in FASTA format.", "danger")
        return redirect(url_for('upload.upload'))

    extraction_code = start_job(sequence)
    return render_template('extraction_code.html', code=extraction_code)
