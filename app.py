# ═══════════════════════════════════════════════════════════════
# STAGE 5 — Desktop App  (DeepSense v2)
# app.py — Full PyQt5 Dashboard
# ═══════════════════════════════════════════════════════════════

import os, sys, json, datetime
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import warnings; warnings.filterwarnings("ignore")
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

import numpy as np
from predict import DeepSensePredictor

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QTableWidget, QTableWidgetItem,
    QHeaderView, QStackedWidget, QProgressBar,
    QGraphicsDropShadowEffect, QFileDialog
)
from PyQt5.QtCore  import Qt, QThread, pyqtSignal
from PyQt5.QtGui   import QColor

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# ── PATHS ─────────────────────────────────────────────────────
MODELS_DIR   = r"C:\vishal files\live in lab\python programs\prototype\new project\saved_models"
HISTORY_FILE = r"C:\vishal files\live in lab\python programs\prototype\new project\history.json"

# ── PALETTE ──────────────────────────────────────────────────
C_BG      = "#F5F7FA"
C_SIDEBAR = "#1A2B4A"
C_SB_H    = "#243860"
C_ACCENT  = "#0077CC"
C_ACCENT2 = "#00AADD"
C_WHITE   = "#FFFFFF"
C_TEXT    = "#1C2B3A"
C_MUTED   = "#5A6A7A"
C_BORDER  = "#DDE3EC"
C_SUCCESS = "#00A878"
C_WARN    = "#F4A623"
C_DANGER  = "#E53935"
C_CARD    = "#FFFFFF"

STYLE = f"""
QMainWindow, QWidget {{ background:{C_BG}; color:{C_TEXT}; font-family:'Segoe UI'; }}
QLabel {{ color:{C_TEXT}; }}
QPushButton {{
    background:{C_ACCENT}; color:white; border:none;
    border-radius:8px; padding:10px 22px; font-size:13px; font-weight:600;
}}
QPushButton:hover   {{ background:{C_ACCENT2}; }}
QPushButton:pressed {{ background:#005FA3; }}
QPushButton#secondary {{
    background:{C_WHITE}; color:{C_ACCENT}; border:2px solid {C_ACCENT};
}}
QPushButton#secondary:hover {{ background:#EAF4FF; }}
QPushButton#nav {{
    background:transparent; color:#A8BBCF; border:none;
    border-radius:10px; padding:13px 20px;
    font-size:13px; font-weight:500; text-align:left;
}}
QPushButton#nav:hover          {{ background:{C_SB_H}; color:white; }}
QPushButton#nav[active="true"] {{ background:{C_ACCENT}; color:white; }}
QFrame#card {{
    background:{C_CARD}; border-radius:14px; border:1px solid {C_BORDER};
}}
QTableWidget {{
    background:{C_WHITE}; border:1px solid {C_BORDER};
    border-radius:10px; gridline-color:{C_BORDER}; font-size:12px;
}}
QTableWidget::item          {{ padding:8px; }}
QTableWidget::item:selected {{ background:#EAF4FF; color:{C_TEXT}; }}
QHeaderView::section {{
    background:#F0F4F8; color:{C_MUTED}; font-weight:600;
    font-size:11px; padding:8px; border:none;
    border-bottom:2px solid {C_BORDER};
}}
QScrollBar:vertical {{ background:{C_BG}; width:8px; border-radius:4px; }}
QScrollBar::handle:vertical {{ background:#C5D0DE; border-radius:4px; min-height:30px; }}
QProgressBar {{ background:{C_BORDER}; border-radius:6px; height:10px; }}
QProgressBar::chunk {{ background:{C_ACCENT}; border-radius:6px; }}
"""

# ── HELPERS ──────────────────────────────────────────────────
def make_card(parent=None):
    f = QFrame(parent); f.setObjectName("card")
    sh = QGraphicsDropShadowEffect()
    sh.setBlurRadius(18); sh.setOffset(0, 3); sh.setColor(QColor(0,0,0,18))
    f.setGraphicsEffect(sh)
    return f

def stat_card(title, value, color=C_ACCENT, icon=""):
    card = make_card(); card.setFixedHeight(110)
    lay  = QVBoxLayout(card); lay.setContentsMargins(20,16,20,16)
    t = QLabel(f"{icon}  {title}" if icon else title)
    t.setStyleSheet(f"color:{C_MUTED}; font-size:11px; font-weight:600; letter-spacing:1px;")
    v = QLabel(str(value))
    v.setStyleSheet(f"color:{color}; font-size:24px; font-weight:700;")
    lay.addWidget(t); lay.addWidget(v)
    return card

def load_history():
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE) as f: return json.load(f)
    except Exception: pass
    return []

def save_history(h):
    try:
        with open(HISTORY_FILE, 'w') as f: json.dump(h[-500:], f, indent=2)
    except Exception: pass

# ── THREADS ───────────────────────────────────────────────────
class PredictionWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    progress = pyqtSignal(int)
    def __init__(self, path, predictor):
        super().__init__(); self.path = path; self.predictor = predictor
    def run(self):
        try:
            self.progress.emit(30)
            r = self.predictor.predict(self.path)
            self.progress.emit(90)
            r["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.progress.emit(100)
            self.finished.emit(r)
        except Exception as e:
            self.error.emit(str(e))

class ModelLoader(QThread):
    done   = pyqtSignal(object)
    error  = pyqtSignal(str)
    status = pyqtSignal(str)
    def run(self):
        try:
            p = DeepSensePredictor(MODELS_DIR)
            p.load(status_callback=lambda m: self.status.emit(m))
            self.done.emit(p)
        except Exception as e:
            self.error.emit(str(e))

# ── DASHBOARD PAGE ────────────────────────────────────────────
class DashboardPage(QWidget):
    def __init__(self, history, parent=None):
        super().__init__(parent); self.history = history; self._build()

    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(30,30,30,30); root.setSpacing(20)
        t = QLabel("🌊  Dashboard Overview")
        t.setStyleSheet(f"font-size:22px; font-weight:700; color:{C_TEXT};")
        root.addWidget(t)
        row = QHBoxLayout(); row.setSpacing(14)
        self.sc_total   = stat_card("TOTAL ANALYZED","0",C_ACCENT, "🎵")
        self.sc_hazard  = stat_card("HAZARDOUS",     "0",C_DANGER, "⚠")
        self.sc_biotic  = stat_card("BIOTIC",        "0",C_SUCCESS,"🐬")
        self.sc_abiotic = stat_card("ABIOTIC",       "0",C_WARN,   "⚙")
        for c in [self.sc_total,self.sc_hazard,self.sc_biotic,self.sc_abiotic]:
            row.addWidget(c)
        root.addLayout(row)
        lbl = QLabel("Recent Predictions")
        lbl.setStyleSheet(f"font-size:15px; font-weight:600; color:{C_TEXT};")
        root.addWidget(lbl)
        cols = ["Time","File","Species","Conf%","Category","Biotic","Distance","Hazardous"]
        self.table = QTableWidget(0,len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(280)
        root.addWidget(self.table); root.addStretch()
        self.refresh()

    def refresh(self):
        def _s(card,val): card.findChildren(QLabel)[1].setText(str(val))
        total  = len(self.history)
        hazard = sum(1 for r in self.history if r.get('hazardous')=='Hazardous')
        biotic = sum(1 for r in self.history if r.get('biotic')=='Biotic')
        _s(self.sc_total,total); _s(self.sc_hazard,hazard)
        _s(self.sc_biotic,biotic); _s(self.sc_abiotic,total-biotic)
        self.table.setRowCount(0)
        for r in reversed(self.history[-12:]):
            row = self.table.rowCount(); self.table.insertRow(row)
            for col,val in enumerate([
                r.get('timestamp',''), r.get('file',''), r.get('species',''),
                f"{r.get('species_conf',0)}%", r.get('category',''),
                r.get('biotic',''), f"{r.get('distance_m',0)} m", r.get('hazardous','')
            ]):
                item = QTableWidgetItem(str(val)); item.setTextAlignment(Qt.AlignCenter)
                if col==7: item.setForeground(QColor(C_DANGER if val=='Hazardous' else C_SUCCESS))
                self.table.setItem(row,col,item)

# ── ANALYZE PAGE ──────────────────────────────────────────────
class AnalyzePage(QWidget):
    def __init__(self, predictor, history, parent=None):
        super().__init__(parent)
        self.predictor=predictor; self.history=history
        self.worker=None; self.audio_path=None
        self._build()

    def _lbl(self,text):
        l=QLabel(text); l.setStyleSheet(f"font-size:13px;font-weight:600;color:{C_TEXT};"); return l

    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(30,30,30,30); root.setSpacing(20)
        t = QLabel("🎙  Analyze Audio")
        t.setStyleSheet(f"font-size:22px; font-weight:700; color:{C_TEXT};")
        root.addWidget(t)

        # upload card
        uc = make_card(); ul = QVBoxLayout(uc); ul.setContentsMargins(30,30,30,30); ul.setSpacing(14)
        self.drop_lbl = QLabel("Drop a WAV / MP3 / FLAC file here\nor click Browse")
        self.drop_lbl.setAlignment(Qt.AlignCenter)
        self.drop_lbl.setStyleSheet(
            f"color:{C_MUTED};font-size:14px;border:2px dashed {C_BORDER};"
            f"border-radius:12px;padding:40px;background:#F9FAFB;")
        self.drop_lbl.setAcceptDrops(True)
        self.drop_lbl.dragEnterEvent = lambda e: e.accept() if e.mimeData().hasUrls() else e.ignore()
        self.drop_lbl.dropEvent      = lambda e: self._load_file(e.mimeData().urls()[0].toLocalFile())
        br = QHBoxLayout(); br.setSpacing(12)
        self.browse_btn  = QPushButton("📂  Browse File")
        self.analyze_btn = QPushButton("▶  Analyze")
        self.analyze_btn.setObjectName("secondary"); self.analyze_btn.setEnabled(False)
        self.browse_btn.clicked.connect(self._browse)
        self.analyze_btn.clicked.connect(self._analyze)
        br.addWidget(self.browse_btn); br.addWidget(self.analyze_btn); br.addStretch()
        self.progress = QProgressBar(); self.progress.setVisible(False)
        ul.addWidget(self.drop_lbl); ul.addLayout(br); ul.addWidget(self.progress)
        root.addWidget(uc)

        # results
        res = QHBoxLayout(); res.setSpacing(16)
        left = QWidget(); ll = QVBoxLayout(left); ll.setSpacing(12)
        g1=QHBoxLayout(); g1.setSpacing(12)
        g2=QHBoxLayout(); g2.setSpacing(12)
        self.c_species  = stat_card("SPECIES",   "—",C_ACCENT, "🐬")
        self.c_conf     = stat_card("CONFIDENCE","—",C_ACCENT2,"📊")
        self.c_category = stat_card("CATEGORY",  "—","#6C63FF","🏷")
        self.c_biotic   = stat_card("BIOTIC",    "—",C_SUCCESS,"🌿")
        self.c_distance = stat_card("DISTANCE",  "—",C_WARN,   "📡")
        self.c_hazard   = stat_card("HAZARDOUS", "—",C_DANGER, "⚠")
        g1.addWidget(self.c_species); g1.addWidget(self.c_conf); g1.addWidget(self.c_category)
        g2.addWidget(self.c_biotic);  g2.addWidget(self.c_distance); g2.addWidget(self.c_hazard)
        self.top3_lbl = QLabel(""); self.top3_lbl.setStyleSheet(f"color:{C_MUTED};font-size:11px;")
        ll.addLayout(g1); ll.addLayout(g2); ll.addWidget(self.top3_lbl); ll.addStretch()

        rc = make_card(); rl = QVBoxLayout(rc); rl.setContentsMargins(16,16,16,16)
        rl.addWidget(self._lbl("Species Probability (Top 10)"))
        self.prob_fig = Figure(figsize=(5,4),facecolor='white')
        self.prob_cv  = FigureCanvas(self.prob_fig)
        rl.addWidget(self.prob_cv); rc.setFixedWidth(400)
        res.addWidget(left,1); res.addWidget(rc)
        root.addLayout(res)

    def _browse(self):
        path,_ = QFileDialog.getOpenFileName(self,"Select Audio","","Audio Files (*.wav *.mp3 *.flac *.ogg)")
        if path: self._load_file(path)

    def _load_file(self,path):
        self.audio_path=path
        self.drop_lbl.setText(f"✅  {os.path.basename(path)}")
        self.drop_lbl.setStyleSheet(
            f"color:{C_SUCCESS};font-size:14px;font-weight:600;"
            f"border:2px solid {C_SUCCESS};border-radius:12px;padding:40px;background:#F0FBF7;")
        self.analyze_btn.setEnabled(True)

    def _analyze(self):
        if not self.audio_path: return
        self.analyze_btn.setEnabled(False); self.browse_btn.setEnabled(False)
        self.progress.setVisible(True); self.progress.setValue(0)
        self.worker = PredictionWorker(self.audio_path, self.predictor)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_result(self,r):
        self.progress.setVisible(False)
        self.analyze_btn.setEnabled(True); self.browse_btn.setEnabled(True)
        hc = C_DANGER  if r['hazardous']=='Hazardous' else C_SUCCESS
        bc = C_SUCCESS if r['biotic']=='Biotic'       else C_WARN
        def _set(card,val,color=None):
            lb=card.findChildren(QLabel)[1]; lb.setText(str(val))
            if color: lb.setStyleSheet(f"color:{color};font-size:22px;font-weight:700;")
        _set(self.c_species,  r['species'])
        _set(self.c_conf,     f"{r['species_conf']}%" + (" ⚠" if r.get('low_confidence') else ""))
        _set(self.c_category, r['category'])
        _set(self.c_biotic,   r['biotic'],    bc)
        _set(self.c_distance, f"{r['distance_m']} m")
        _set(self.c_hazard,   r['hazardous'], hc)
        self.top3_lbl.setText("  Top-3:  " + "   |   ".join(
            f"{s} ({c}%)" for s,c in r.get('species_top3',[])))

        self.prob_fig.clear(); ax = self.prob_fig.add_subplot(111)
        labels=r['species_labels']; probs=r['species_probs']
        ti = np.argsort(probs)[-10:]
        tl = [labels[i] for i in ti]; tv = [probs[i]*100 for i in ti]
        cols=[C_ACCENT if l==r['species'] else C_BORDER for l in tl]
        bars=ax.barh(tl,tv,color=cols,height=0.55)
        for bar,val in zip(bars,tv):
            ax.text(bar.get_width()+0.3,bar.get_y()+bar.get_height()/2,
                    f"{val:.1f}%",va='center',fontsize=8,color=C_MUTED)
        ax.set_xlabel("Probability (%)",fontsize=9,color=C_MUTED); ax.set_xlim(0,115)
        ax.tick_params(labelsize=8)
        for sp in ['top','right']: ax.spines[sp].set_visible(False)
        self.prob_fig.patch.set_facecolor('white'); self.prob_fig.tight_layout(); self.prob_cv.draw()
        self.history.append(r); save_history(self.history)

    def _on_error(self,msg):
        self.progress.setVisible(False)
        self.analyze_btn.setEnabled(True); self.browse_btn.setEnabled(True)
        self.drop_lbl.setText(f"❌  Error: {msg}")
        self.drop_lbl.setStyleSheet(
            f"color:{C_DANGER};font-size:12px;border:2px solid {C_DANGER};"
            f"border-radius:12px;padding:40px;background:#FFF5F5;")

# ── HISTORY PAGE ──────────────────────────────────────────────
class HistoryPage(QWidget):
    def __init__(self,history,parent=None):
        super().__init__(parent); self.history=history; self._build()

    def _build(self):
        root=QVBoxLayout(self); root.setContentsMargins(30,30,30,30); root.setSpacing(16)
        hdr=QHBoxLayout()
        t=QLabel("📋  Prediction History")
        t.setStyleSheet(f"font-size:22px;font-weight:700;color:{C_TEXT};")
        clr=QPushButton("🗑  Clear"); clr.setObjectName("secondary")
        clr.setFixedWidth(120); clr.clicked.connect(self._clear)
        hdr.addWidget(t); hdr.addStretch(); hdr.addWidget(clr)
        root.addLayout(hdr)
        cols=["Time","File","Species","Conf%","Category","Biotic","Distance","Hazardous"]
        self.table=QTableWidget(0,len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table); self.refresh()

    def refresh(self):
        self.table.setRowCount(0)
        for r in reversed(self.history):
            row=self.table.rowCount(); self.table.insertRow(row)
            for col,val in enumerate([
                r.get('timestamp',''), r.get('file',''), r.get('species',''),
                f"{r.get('species_conf',0)}%", r.get('category',''),
                r.get('biotic',''), f"{r.get('distance_m',0)} m", r.get('hazardous','')
            ]):
                item=QTableWidgetItem(str(val)); item.setTextAlignment(Qt.AlignCenter)
                if col==7: item.setForeground(QColor(C_DANGER if val=='Hazardous' else C_SUCCESS))
                self.table.setItem(row,col,item)

    def _clear(self):
        self.history.clear(); save_history(self.history); self.table.setRowCount(0)

# ── CHARTS PAGE ───────────────────────────────────────────────
class ChartsPage(QWidget):
    def __init__(self,history,parent=None):
        super().__init__(parent); self.history=history; self._build()

    def _lbl(self,text):
        l=QLabel(text); l.setStyleSheet(f"font-size:13px;font-weight:600;color:{C_TEXT};margin-bottom:4px;"); return l

    def _build(self):
        root=QVBoxLayout(self); root.setContentsMargins(30,30,30,30); root.setSpacing(20)
        hdr=QHBoxLayout()
        t=QLabel("📈  Analytics"); t.setStyleSheet(f"font-size:22px;font-weight:700;color:{C_TEXT};")
        ref=QPushButton("🔄  Refresh"); ref.setFixedWidth(130); ref.clicked.connect(self._draw)
        hdr.addWidget(t); hdr.addStretch(); hdr.addWidget(ref); root.addLayout(hdr)
        row1=QHBoxLayout(); row1.setSpacing(16)
        self.fig1=Figure(figsize=(4,3.2),facecolor='white'); self.cv1=FigureCanvas(self.fig1)
        self.fig2=Figure(figsize=(4,3.2),facecolor='white'); self.cv2=FigureCanvas(self.fig2)
        self.fig3=Figure(figsize=(4,3.2),facecolor='white'); self.cv3=FigureCanvas(self.fig3)
        for fig,cv,lbl_txt in [(self.fig1,self.cv1,"Species Distribution"),
                                (self.fig2,self.cv2,"Hazardous vs Safe"),
                                (self.fig3,self.cv3,"Biotic vs Abiotic")]:
            card=make_card(); lay=QVBoxLayout(card); lay.setContentsMargins(16,16,16,16)
            lay.addWidget(self._lbl(lbl_txt)); lay.addWidget(cv); row1.addWidget(card)
        root.addLayout(row1)
        c4=make_card(); l4=QVBoxLayout(c4); l4.setContentsMargins(16,16,16,16)
        l4.addWidget(self._lbl("Category Distribution"))
        self.fig4=Figure(figsize=(12,3),facecolor='white'); self.cv4=FigureCanvas(self.fig4)
        l4.addWidget(self.cv4); root.addWidget(c4)
        self._draw()

    def _draw(self):
        PAL=[C_ACCENT,C_ACCENT2,C_SUCCESS,C_WARN,C_DANGER,"#6C63FF","#FF6584","#43AA8B","#F9C74F","#90BE6D"]
        def empty(fig,cv):
            fig.clear(); ax=fig.add_subplot(111)
            ax.text(0.5,0.5,"No data yet",ha='center',va='center',color=C_MUTED,fontsize=12,transform=ax.transAxes)
            ax.axis('off'); fig.tight_layout(); cv.draw()
        if not self.history:
            for f,c in [(self.fig1,self.cv1),(self.fig2,self.cv2),(self.fig3,self.cv3),(self.fig4,self.cv4)]: empty(f,c)
            return
        sp={};haz={"Hazardous":0,"Safe":0};bio={};cat={}
        for r in self.history:
            s=r.get('species','?'); sp[s]=sp.get(s,0)+1
            h=r.get('hazardous','Safe'); haz[h]+=1
            b=r.get('biotic','?'); bio[b]=bio.get(b,0)+1
            c=r.get('category','?'); cat[c]=cat.get(c,0)+1
        self.fig1.clear(); ax=self.fig1.add_subplot(111)
        ax.pie(list(sp.values()),labels=list(sp.keys()),autopct='%1.0f%%',startangle=140,
               colors=PAL,textprops={'fontsize':7},wedgeprops={'linewidth':1.5,'edgecolor':'white'})
        self.fig1.patch.set_facecolor('white'); self.fig1.tight_layout(); self.cv1.draw()
        self.fig2.clear(); ax=self.fig2.add_subplot(111)
        ax.pie([haz["Hazardous"],haz["Safe"]],labels=["Hazardous","Safe"],autopct='%1.0f%%',
               colors=[C_DANGER,C_SUCCESS],startangle=90,
               wedgeprops=dict(width=0.55,edgecolor='white',linewidth=2),textprops={'fontsize':9})
        self.fig2.patch.set_facecolor('white'); self.fig2.tight_layout(); self.cv2.draw()
        self.fig3.clear(); ax=self.fig3.add_subplot(111)
        ax.bar(list(bio.keys()),list(bio.values()),color=[C_SUCCESS,C_WARN][:len(bio)],width=0.45,edgecolor='white')
        ax.set_ylabel("Count",fontsize=9); ax.tick_params(labelsize=9)
        for sp2 in ['top','right']: ax.spines[sp2].set_visible(False)
        self.fig3.patch.set_facecolor('white'); self.fig3.tight_layout(); self.cv3.draw()
        self.fig4.clear(); ax=self.fig4.add_subplot(111)
        ax.bar(list(cat.keys()),list(cat.values()),color=PAL[:len(cat)],width=0.5,edgecolor='white')
        ax.set_ylabel("Count",fontsize=9); ax.tick_params(labelsize=9)
        for sp2 in ['top','right']: ax.spines[sp2].set_visible(False)
        self.fig4.patch.set_facecolor('white'); self.fig4.tight_layout(); self.cv4.draw()

# ── MAIN WINDOW ───────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self,predictor,history):
        super().__init__()
        self.predictor=predictor; self.history=history
        self.setWindowTitle("🌊  DeepSense v2 — Underwater Audio Analyzer")
        self.setMinimumSize(1200,760); self._build()

    def _build(self):
        central=QWidget(); self.setCentralWidget(central)
        main=QHBoxLayout(central); main.setContentsMargins(0,0,0,0); main.setSpacing(0)
        sb=QFrame(); sb.setFixedWidth(220)
        sb.setStyleSheet(f"background:{C_SIDEBAR};border:none;")
        sbl=QVBoxLayout(sb); sbl.setContentsMargins(14,24,14,24); sbl.setSpacing(6)
        logo=QLabel("🌊  DeepSense v2")
        logo.setStyleSheet("color:white;font-size:16px;font-weight:700;padding:8px 6px 20px 6px;")
        sbl.addWidget(logo)
        self.nav_btns=[]
        for lbl,idx in [("🏠  Dashboard",0),("🎙  Analyze",1),("📋  History",2),("📈  Charts",3)]:
            btn=QPushButton(lbl); btn.setObjectName("nav")
            btn.clicked.connect(lambda _,i=idx: self._switch(i))
            sbl.addWidget(btn); self.nav_btns.append(btn)
        sbl.addStretch()
        ver=QLabel("v2.0  •  Offline"); ver.setStyleSheet(f"color:#4A6080;font-size:10px;padding:4px 6px;")
        sbl.addWidget(ver)
        self.stack=QStackedWidget()
        self.pg_dash    = DashboardPage(self.history)
        self.pg_analyze = AnalyzePage(self.predictor, self.history)
        self.pg_history = HistoryPage(self.history)
        self.pg_charts  = ChartsPage(self.history)
        orig=self.pg_analyze._on_result
        def _patched(r,orig=orig):
            orig(r); self.pg_dash.refresh(); self.pg_history.refresh()
        self.pg_analyze._on_result=_patched
        for pg in [self.pg_dash,self.pg_analyze,self.pg_history,self.pg_charts]:
            self.stack.addWidget(pg)
        main.addWidget(sb); main.addWidget(self.stack,1)
        self._switch(0)

    def _switch(self,idx):
        self.stack.setCurrentIndex(idx)
        for i,btn in enumerate(self.nav_btns):
            btn.setProperty("active","true" if i==idx else "false")
            btn.style().unpolish(btn); btn.style().polish(btn)

# ── SPLASH ────────────────────────────────────────────────────
class LoadingScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint)
        self.setFixedSize(440,220)
        self.setStyleSheet(f"background:{C_WHITE};border-radius:16px;")
        lay=QVBoxLayout(self); lay.setContentsMargins(40,40,40,40); lay.setSpacing(14)
        logo=QLabel("🌊  DeepSense v2"); logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet(f"font-size:24px;font-weight:700;color:{C_ACCENT};")
        self.status=QLabel("Initializing..."); self.status.setAlignment(Qt.AlignCenter)
        self.status.setStyleSheet(f"color:{C_MUTED};font-size:13px;")
        self.bar=QProgressBar(); self.bar.setRange(0,0); self.bar.setFixedHeight(8)
        lay.addWidget(logo); lay.addWidget(self.status); lay.addWidget(self.bar)
        sc=QApplication.primaryScreen().geometry()
        self.move(sc.center()-self.rect().center())
    def set_status(self,msg): self.status.setText(msg)

# ── ENTRY ─────────────────────────────────────────────────────
def main():
    app=QApplication(sys.argv); app.setStyleSheet(STYLE)
    splash=LoadingScreen(); splash.show()
    history=load_history()
    loader=ModelLoader()
    loader.status.connect(splash.set_status)
    def on_done(predictor):
        splash.close()
        win=MainWindow(predictor,history); win.show(); app._win=win
    def on_error(msg): splash.set_status(f"❌ {msg}")
    loader.done.connect(on_done); loader.error.connect(on_error)
    loader.start(); sys.exit(app.exec_())

if __name__=="__main__":
    main()
