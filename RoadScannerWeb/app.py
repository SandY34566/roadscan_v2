from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from functools import wraps
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = "kunci_rahasia_informatika"

# --- DATABASE & UPLOAD CONFIG ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///road_scanner.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
db = SQLAlchemy(app)

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Tabel 1: Untuk Laporan Jalan
class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    nama = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), nullable=False)
    no_telp = db.Column(db.String(20), nullable=True) 
    alamat = db.Column(db.Text, nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    scan_result = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False, default=0.0) 
    timestamp = db.Column(db.DateTime, default=datetime.now)
    status = db.Column(db.String(20), default='pending')

# Tabel 2: Untuk Manajemen Multi-Admin
class UserAdmin(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(50), nullable=False)
    role = db.Column(db.String(20), default='admin') # Bisa 'superadmin' atau 'admin'

with app.app_context():
    db.create_all()
    # Buat akun Super Admin default (admin / 123) jika belum ada di database
    if not UserAdmin.query.filter_by(username='admin').first():
        default_admin = UserAdmin(username='admin', password='123', role='superadmin')
        db.session.add(default_admin)
        db.session.commit()

# --- MODEL AI ---
MODEL_PATH = 'model/road_scanner_multiclass.h5' 
model = load_model(MODEL_PATH)
KELAS_JALAN = ['Jalan Kategori Baik', 'Jalan Kurang Baik', 'Jalan Rusak']

def scan_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    
    prediction = model.predict(img)[0]
    index_tertinggi = np.argmax(prediction)
    skor_confidence = round(float(prediction[index_tertinggi]) * 100, 2)
    return KELAS_JALAN[index_tertinggi], skor_confidence

# --- AUTH LOGIC ---
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# --- ROUTES ---
@app.route('/', methods=['GET'])
def index():
    laporan_acc = Report.query.filter_by(status='accepted').order_by(Report.timestamp.desc()).all()
    return render_template('index.html', hasil_laporan=None, laporan_acc=laporan_acc)

@app.route('/scan', methods=['POST'])
def process_scan():
    hasil_laporan = None
    
    nama = request.form.get('nama')
    email = request.form.get('email')
    no_telp = request.form.get('no_telp', '') 
    alamat = request.form.get('alamat')
    lat = request.form.get('latitude')
    lng = request.form.get('longitude')
    file = request.files.get('image') 
    
    if file and lat and lng:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        hasil_scan, skor_conf = scan_image(filepath)
        
        if skor_conf >= 80.0:
            new_rep = Report(
                nama=nama, email=email, no_telp=no_telp, alamat=alamat,
                image_path=filepath.replace('\\', '/'), latitude=float(lat), 
                longitude=float(lng), scan_result=hasil_scan, confidence=skor_conf
            )
            db.session.add(new_rep)
            db.session.commit()
            keterangan_bawah = "*Laporan berhasil! Telah masuk ke antrean untuk divalidasi oleh Administrator."
        else:
            if os.path.exists(filepath):
                os.remove(filepath)
            keterangan_bawah = f"*LAPORAN DITOLAK: AI kurang yakin dengan foto Anda (hanya {skor_conf}%). Syarat minimal adalah 80%. Silakan foto ulang objek dengan lebih jelas!"

        hasil_laporan = {
            "nama": nama, "alamat": alamat, "hasil_ai": hasil_scan,
            "confidence": skor_conf, "image_path": filepath.replace('\\', '/') if skor_conf >= 80.0 else None, 
            "keterangan": keterangan_bawah
        }
    
    laporan_acc = Report.query.filter_by(status='accepted').order_by(Report.timestamp.desc()).all()
    return render_template('index.html', hasil_laporan=hasil_laporan, laporan_acc=laporan_acc)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # LOGIKA BARU: Cek login dari Database, bukan hardcode lagi
        input_username = request.form['username']
        input_password = request.form['password']
        
        user = UserAdmin.query.filter_by(username=input_username, password=input_password).first()
        
        if user:
            session['logged_in'] = True
            session['username'] = user.username # Simpan nama admin yang login
            session['role'] = user.role # Simpan role admin
            return redirect(url_for('admin'))
            
        flash("Login Gagal! Username atau password tidak terdaftar.")
    return render_template('login.html')

@app.route('/admin')
@login_required
def admin():
    pending_reports = Report.query.filter_by(status='pending').order_by(Report.timestamp.desc()).all()
    history_reports = Report.query.filter_by(status='accepted').order_by(Report.timestamp.desc()).all()
    
    # Ambil data semua admin untuk ditampilkan di tabel Manajemen Admin
    daftar_admin = UserAdmin.query.all()
    
    return render_template('admin.html', pending=pending_reports, history=history_reports, admins=daftar_admin)

@app.route('/admin/action/<int:id>/<action>')
@login_required
def admin_action(id, action):
    rep = Report.query.get(id)
    if action == 'accept':
        rep.status = 'accepted'
    else:
        if os.path.exists(rep.image_path):
            os.remove(rep.image_path)
        db.session.delete(rep)
    db.session.commit()
    return redirect(url_for('admin'))

# FITUR BARU: Tambah Admin Baru
@app.route('/admin/tambah_admin', methods=['POST'])
@login_required
def tambah_admin():
    if session.get('role') != 'superadmin':
        return "Akses Ditolak. Hanya Super Admin yang bisa menambah admin baru.", 403
        
    new_username = request.form.get('username')
    new_password = request.form.get('password')
    
    # Cek apakah username sudah dipakai
    cek_user = UserAdmin.query.filter_by(username=new_username).first()
    if not cek_user:
        admin_baru = UserAdmin(username=new_username, password=new_password, role='admin')
        db.session.add(admin_baru)
        db.session.commit()
    
    return redirect(url_for('admin'))

# FITUR BARU: Hapus Admin
@app.route('/admin/hapus_admin/<int:id>')
@login_required
def hapus_admin(id):
    if session.get('role') != 'superadmin':
        return "Akses Ditolak. Hanya Super Admin yang bisa menghapus admin.", 403
        
    admin_dihapus = UserAdmin.query.get(id)
    
    # Keamanan: Jangan biarkan superadmin utama (admin) dihapus
    if admin_dihapus and admin_dihapus.username != 'admin':
        db.session.delete(admin_dihapus)
        db.session.commit()
        
    return redirect(url_for('admin'))

@app.route('/logout')
def logout():
    session.clear() # Bersihkan semua session saat logout
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)