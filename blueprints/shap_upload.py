import gc
import os
import re
import secrets
import string

from flask import (Blueprint, render_template, request, send_from_directory, flash, redirect,
                   url_for, current_app, abort)

from backend_codes.shap import process_fasta

bp = Blueprint("shap_upload", __name__, url_prefix="/")

ALLOWED_EXTENSIONS = {"xlsx"}
MAX_FILE_SIZE = 2 * 1024 * 1024  # 2MB
SAFE_SHAP_NAME = re.compile(r'^[A-Za-z0-9]{10,40}_shap_output\.png$')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_extraction_code(length=10):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))


def async_process_shap(app, input_file, model_weights, output_file, extraction_code, delete_input):
    status = app.config['PROCESSING_STATUS']
    with app.app_context():
        try:
            status[extraction_code]['status'] = 'processing'
            process_fasta(input_file, model_weights, output_file)
            status[extraction_code] = {
                'status': 'completed',
                'output_file': os.path.basename(output_file),
            }
        except Exception as e:
            app.logger.exception(f"Error during SHAP processing ({extraction_code}): {e}")
            status[extraction_code] = {'status': 'failed'}
        finally:
            if delete_input:
                try:
                    os.remove(input_file)
                except OSError:
                    pass
            gc.collect()


def start_shap_job(input_file, delete_input):
    app = current_app._get_current_object()
    extraction_code = generate_extraction_code()
    output_file = os.path.join(app.config['JOB_DIR'], f"{extraction_code}_shap_output.png")
    app.config['PROCESSING_STATUS'][extraction_code] = {'status': 'queued'}
    app.job_executor.submit(async_process_shap, app, input_file, app.model_shap_path,
                            output_file, extraction_code, delete_input)
    return extraction_code


@bp.route("/shap_upload", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        file = request.files.get('file')
        if not (file and allowed_file(file.filename)):
            flash("Invalid file type! Please upload an .xlsx file.")
            return redirect(url_for('shap_upload.upload_file'))

        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        if size > MAX_FILE_SIZE:
            flash('File is too large! Please upload a file smaller than 2MB.')
            return redirect(url_for('shap_upload.upload_file'))

        # Never use the client's filename on disk.
        input_file = os.path.join(current_app.config['JOB_DIR'],
                                  f"upload_{secrets.token_hex(8)}.xlsx")
        file.save(input_file)
        extraction_code = start_shap_job(input_file, delete_input=True)
        return render_template("shap_extraction_code.html", code=extraction_code)

    return render_template("Data.html")


@bp.route("/check_shap_status", methods=["POST"])
def check_status():
    extraction_code = request.form.get('extraction_code')
    status_info = current_app.config['PROCESSING_STATUS'].get(extraction_code)

    if not status_info or 'progress' in status_info:  # unknown, or a prediction (not SHAP) code
        flash("Invalid extraction code. Please try again.")
        return redirect(url_for('shap_upload.upload_file'))

    if status_info['status'] in ('queued', 'processing'):
        flash("Your file is still being processed. Please check back later.")
        return redirect(url_for('shap_upload.upload_file'))

    if status_info['status'] == 'failed':
        flash("Processing failed. Please check your file and try again.")
        return redirect(url_for('shap_upload.upload_file'))

    return render_template('status.html',
                           output_filename=status_info['output_file'],
                           output_file=status_info['output_file'])


@bp.route("/download/<filename>", methods=['GET'])
def download_shap(filename):
    if not SAFE_SHAP_NAME.match(filename):
        abort(404)
    return send_from_directory(current_app.config['JOB_DIR'], filename, as_attachment=True)


@bp.route("/run_shap_example_data", methods=["POST"])
def run_shap_example_data():
    example_path = os.path.join(current_app.root_path, 'static', 'test_data.xlsx')
    if not os.path.exists(example_path):
        flash("Example file not found.", "error")
        return redirect(url_for('shap_upload.upload_file'))

    extraction_code = start_shap_job(example_path, delete_input=False)
    return render_template("shap_extraction_code.html", code=extraction_code)
