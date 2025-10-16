import json
import time
import os
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Early Warning System for Student Success", layout="wide")

# Global styles: white backgrounds everywhere, black text
st.markdown(
	"""
	<style>
	:root { --app-bg: #ffffff; }
	html, body, .stApp { background: var(--app-bg) !important; }
	/* Text color */
	*, html, body { color: #000000 !important; }
	h1, h2, h3, h4, h5, h6, p, span, div, label, li, code, pre, strong, em, a { color: #000000 !important; }
	/* Sidebar background */
	[data-testid="stSidebar"], .stSidebar { background: #ffffff !important; color: #000000 !important; }
	/* Inputs and widgets */
	input, textarea, select { background-color: #ffffff !important; color: #000000 !important; }
	input::placeholder, textarea::placeholder { color: #000000 !important; opacity: 0.6; }
	.stTextInput input { background-color: #ffffff !important; color: #000000 !important; }
	.stNumberInput input { background-color: #ffffff !important; color: #000000 !important; }
	.stTextArea textarea { background-color: #ffffff !important; color: #000000 !important; }
	.stSelectbox div[role="combobox"], .stSelectbox div[data-baseweb="select"] { background-color: #ffffff !important; color: #000000 !important; }
	[data-baseweb="select"] *, [data-baseweb="select"] div, [data-baseweb="select"] li { color: #000000 !important; background-color: #ffffff !important; }
	ul[role="listbox"] li, [role="option"] { color: #000000 !important; background-color: #ffffff !important; }
	.stSlider, .stSlider label, .stSlider span { color: #000000 !important; }
	/* Buttons */
	.stButton button, .stDownloadButton button { color: #000000 !important; background-color: #f3f4f6 !important; border: 1px solid #e5e7eb !important; }
	/* Tables */
	.stDataFrame, .stTable { background: #ffffff !important; color: #000000 !important; }
	/* Expanders and tabs */
	.stExpander, .stTabs, .stTab { color: #000000 !important; }
	/* Charts text */
	svg text { fill: #000000 !important; stroke: none !important; }
	/* File uploader dropzone */
	[data-testid="stFileUploaderDropzone"] { background-color: #e6f0ff !important; border: 1px dashed #bcd3ff !important; }
	[data-testid="stFileUploaderDropzone"] * { color: #000000 !important; }
	/* Small widget boxes */
	.stTextInput > div, .stNumberInput > div, .stSelectbox > div, .stMultiSelect > div, .stDateInput > div, .stTimeInput > div { background-color: #ffffff !important; border: 1px solid #e5e7eb !important; border-radius: 8px !important; }
	.stRadio, .stCheckbox { background-color: #ffffff !important; border: 1px solid #e5e7eb !important; border-radius: 8px !important; padding: 8px !important; }
	/* DataFrame wrapper */
	[data-testid="stDataFrame"] { background-color: #ffffff !important; border: 1px solid #e5e7eb !important; border-radius: 8px !important; }
	/* Code blocks */
	pre, code { background-color: #ffffff !important; color: #000000 !important; }
	/* Header card */
	.app-header {background: linear-gradient(90deg, #e6f0ff, #fff1e6); padding: 14px 20px; border-radius: 10px; color: #000000; margin-bottom: 12px; border: 1px solid #e5e7eb; box-shadow: 0 2px 4px rgba(0,0,0,0.05);} 
	.app-header h1 {margin: 0; font-size: 24px; font-weight: 700; color: #000000 !important;}
	.app-header p {margin: 0; opacity: 0.9; color: #000000 !important;}
	</style>
	""",
	unsafe_allow_html=True,
)

st.markdown(
	"""
	<div class="app-header">
		<h1>AI Early Warning System for Student Success</h1>
		<p>Early warning, engagement insights, and actionable interventions</p>
	</div>
	""",
	unsafe_allow_html=True,
)

# -----------------------------
# Session State Initialization
# -----------------------------

def _default_api_url() -> str:
	return os.environ.get("API_URL", DEFAULT_API_URL)

if "settings" not in st.session_state:
	st.session_state.settings = {
		"api_url": _default_api_url(),
		"risk_threshold": 0.6,
		"model": "xgboost",
	}
if "events" not in st.session_state:
	st.session_state.events: List[Dict[str, Any]] = []
if "last_predictions" not in st.session_state:
	st.session_state.last_predictions: List[Dict[str, Any]] = []
if "last_alerts" not in st.session_state:
	st.session_state.last_alerts: List[Dict[str, Any]] = []
if "data_df" not in st.session_state:
	st.session_state.data_df = pd.DataFrame()


def track(event: str, **kwargs: Any) -> None:
	st.session_state.events.append({"ts": time.time(), "event": event, **kwargs})


# -----------------------------
# Sidebar: Global Settings
# -----------------------------
with st.sidebar:
	st.header("Controls")
	api_url = st.text_input("API URL", st.session_state.settings["api_url"])  # type: ignore[index]
	threshold = st.slider("Risk Threshold", 0.0, 1.0, float(st.session_state.settings["risk_threshold"]))  # type: ignore[index]
	model_choice = st.selectbox("Model", ["xgboost", "random_forest", "logistic"], index=["xgboost", "random_forest", "logistic"].index(st.session_state.settings["model"]))  # type: ignore[index]
	col_a, col_b = st.columns(2)
	with col_a:
		if st.button("Save Settings"):
			st.session_state.settings.update({"api_url": api_url, "risk_threshold": threshold, "model": model_choice})
			track("settings_saved", api_url=api_url, threshold=threshold, model=model_choice)
			st.success("Settings saved.")
	with col_b:
		if st.button("Test API Connection"):
			try:
				resp = requests.get(f"{api_url}/health", timeout=10)
				resp.raise_for_status()
				st.success(f"API OK: {resp.json()}")
				track("health_ok")
			except Exception as e:
				st.error(f"API unreachable: {e}")
				track("health_fail", error=str(e))

# -----------------------------
# Tabs (Task Bar)
# -----------------------------
T1, T2, T3, T4, T5, TF = st.tabs(["Data", "Predict", "Alerts", "Settings", "Activity Log", "Files"])

# -----------------------------
# Tab F: Files (File/Folder manager)
# -----------------------------
with TF:
	st.subheader("Project Files")
	BASE_DIR = os.getcwd()
	if "file_browser" not in st.session_state:
		st.session_state.file_browser = {
			"cwd": BASE_DIR,
			"selected": None,
			"editor_text": "",
		}

	def _safe_join(root: str, sub: str) -> str:
		p = os.path.normpath(os.path.join(root, sub))
		if not p.startswith(os.path.normpath(root)):
			raise ValueError("Invalid path")
		return p

	cwd = st.text_input("Current folder", st.session_state.file_browser["cwd"])  # type: ignore[index]
	if cwd != st.session_state.file_browser["cwd"]:
		try:
			st.session_state.file_browser["cwd"] = _safe_join(BASE_DIR, os.path.relpath(cwd, BASE_DIR))
		except Exception as e:
			st.error(f"Path error: {e}")
			st.session_state.file_browser["cwd"] = BASE_DIR

	col_nav1, col_nav2, col_nav3 = st.columns([1,1,2])
	with col_nav1:
		if st.button("Up One Level"):
			parent = os.path.dirname(st.session_state.file_browser["cwd"])  # type: ignore[index]
			if parent.startswith(os.path.normpath(BASE_DIR)):
				st.session_state.file_browser["cwd"] = parent
			else:
				st.warning("Already at project root")
	with col_nav2:
		new_folder = st.text_input("New folder name", key="new_folder_name")
		if st.button("Create Folder") and new_folder:
			try:
				os.makedirs(_safe_join(st.session_state.file_browser["cwd"], new_folder), exist_ok=False)  # type: ignore[index]
				st.success("Folder created.")
			except Exception as e:
				st.error(f"Create folder failed: {e}")
	with col_nav3:
		upl = st.file_uploader("Upload file", type=None)
		if upl is not None:
			try:
				path = _safe_join(st.session_state.file_browser["cwd"], upl.name)  # type: ignore[index]
				with open(path, "wb") as f:
					f.write(upl.getbuffer())
				st.success(f"Uploaded {upl.name}")
			except Exception as e:
				st.error(f"Upload failed: {e}")

	# Directory listing
	try:
		entries = sorted(os.listdir(st.session_state.file_browser["cwd"]))  # type: ignore[index]
		dirs = [e for e in entries if os.path.isdir(os.path.join(st.session_state.file_browser["cwd"], e))]  # type: ignore[index]
		files = [e for e in entries if os.path.isfile(os.path.join(st.session_state.file_browser["cwd"], e))]  # type: ignore[index]
	except Exception as e:
		st.error(f"List error: {e}")
		dirs, files = [], []

	col_list1, col_list2 = st.columns(2)
	with col_list1:
		st.markdown("#### Folders")
		choose_dir = st.selectbox("Open folder", ["."] + dirs, index=0)
		if st.button("Open Folder") and choose_dir:
			new_cwd = _safe_join(st.session_state.file_browser["cwd"], choose_dir)  # type: ignore[index]
			if os.path.isdir(new_cwd):
				st.session_state.file_browser["cwd"] = new_cwd
	with col_list2:
		st.markdown("#### Files")
		choose_file = st.selectbox("Select file", files, index=0 if files else None)
		dl_col, del_col = st.columns(2)
		with dl_col:
			if choose_file:
				file_path = os.path.join(st.session_state.file_browser["cwd"], choose_file)  # type: ignore[index]
				try:
					with open(file_path, "rb") as f:
						data = f.read()
					st.download_button("Download", data=data, file_name=choose_file)
				except Exception:
					pass
		with del_col:
			if choose_file and st.button("Delete File"):
				try:
					os.remove(os.path.join(st.session_state.file_browser["cwd"], choose_file))  # type: ignore[index]
					st.success("Deleted.")
				except Exception as e:
					st.error(f"Delete failed: {e}")

	# File editor
	st.markdown("### Editor")
	if choose_file:
		file_path = os.path.join(st.session_state.file_browser["cwd"], choose_file)  # type: ignore[index]
		try:
			# Only load text files for editing
			with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
				content = f.read()
			st.session_state.file_browser["editor_text"] = content
		except Exception as e:
			st.info("Binary or unreadable file selected.")
			st.session_state.file_browser["editor_text"] = ""
		editor_val = st.text_area("Content", value=st.session_state.file_browser.get("editor_text", ""), height=300)
		if st.button("Save Changes"):
			try:
				with open(file_path, "w", encoding="utf-8") as f:
					f.write(editor_val)
				st.success("Saved.")
			except Exception as e:
				st.error(f"Save failed: {e}")

# -----------------------------
# Tab 1: Data
# -----------------------------
with T1:
	st.subheader("Student Data")
	uploaded = st.file_uploader("Upload CSV of student records", type=["csv"]) 
	if uploaded is not None:
		try:
			df = pd.read_csv(uploaded)
			st.session_state.data_df = df
			st.dataframe(df.head(25), use_container_width=True)
			track("data_uploaded", rows=len(df))
		except Exception as e:
			st.error(f"Failed to read CSV: {e}")

	st.markdown("Or enter a single student record:")
	with st.form("manual_entry"):
		c1, c2, c3 = st.columns(3)
		with c1:
			student_id = st.text_input("Student ID", "S-001")
			grade_avg = st.number_input("Grade Average", 0.0, 100.0, 72.0)
			missing = st.number_input("Missing Assignments", 0, 100, 2)
		with c2:
			attendance_percent = st.slider("Attendance (%)", 50, 100, 82)
			lms_logins = st.number_input("LMS Logins / week", 0.0, 100.0, 1.0)
		with c3:
			time_on_task = st.number_input("Time on Task (min)", 0.0, 2000.0, 55.0)
			prior = st.selectbox("Prior Risk Flag", [0, 1], index=0)
		submitted = st.form_submit_button("Add to Data Table")
		if submitted:
			row = {
				"student_id": student_id,
				"grade_avg": grade_avg,
				"attendance_rate": float(attendance_percent) / 100.0,
				"lms_logins_per_week": lms_logins,
				"time_on_task_minutes": time_on_task,
				"missing_assignments": int(missing),
				"prior_risk_flag": int(prior),
			}
			st.session_state.data_df = pd.concat([st.session_state.data_df, pd.DataFrame([row])], ignore_index=True)
			track("row_added", **row)
			st.success("Row added to data table.")

	# Row deletion controls
	if not st.session_state.data_df.empty:
		st.markdown("### Delete Rows")
		key_field = "student_id" if "student_id" in st.session_state.data_df.columns else None
		if key_field:
			options = st.session_state.data_df[key_field].astype(str).tolist()
			to_delete = st.multiselect("Select Student IDs to delete", options)
		else:
			options = st.session_state.data_df.index.astype(str).tolist()
			to_delete = st.multiselect("Select Row Indices to delete", options)
		col_del1, col_del2 = st.columns([1,1])
		with col_del1:
			if st.button("Delete Selected", disabled=len(to_delete) == 0):
				before = len(st.session_state.data_df)
				if key_field:
					st.session_state.data_df = st.session_state.data_df[~st.session_state.data_df[key_field].astype(str).isin(to_delete)].reset_index(drop=True)
				else:
					idx_int = set(int(x) for x in to_delete)
					st.session_state.data_df = st.session_state.data_df.drop(st.session_state.data_df.index[list(idx_int)]).reset_index(drop=True)
				after = len(st.session_state.data_df)
				track("rows_deleted", count=before - after, keys=to_delete)
				st.success(f"Deleted {before - after} row(s).")
		with col_del2:
			if st.button("Clear All Rows", type="secondary"):
				count = len(st.session_state.data_df)
				st.session_state.data_df = pd.DataFrame()
				track("rows_cleared", count=count)
				st.success("All rows cleared.")

	st.caption("Download current data as CSV")
	csv = st.session_state.data_df.to_csv(index=False).encode("utf-8") if not st.session_state.data_df.empty else b""
	st.download_button("Download Data", data=csv, file_name="student_data.csv", mime="text/csv", disabled=st.session_state.data_df.empty)

# -----------------------------
# Helpers
# -----------------------------

def api_post_predict(records: List[dict]) -> Dict[str, Any]:
	url = f"{st.session_state.settings['api_url']}/predict"
	track("api_call_predict", count=len(records))
	resp = requests.post(url, json={"records": records}, timeout=30)
	resp.raise_for_status()
	return resp.json()


def api_get_alerts() -> Dict[str, Any]:
	url = f"{st.session_state.settings['api_url']}/alerts"
	track("api_call_alerts")
	resp = requests.get(url, timeout=30)
	resp.raise_for_status()
	return resp.json()

# -----------------------------
# Tab 2: Predict
# -----------------------------
with T2:
	st.subheader("Risk Prediction")
	left, right = st.columns([3, 2])
	with left:
		if st.session_state.data_df.empty:
			st.info("Upload or add records in the Data tab first.")
		else:
			st.dataframe(st.session_state.data_df, use_container_width=True)
	with right:
		st.markdown("Run predictions for the current table:")
		if st.button("Predict Risk for Table", use_container_width=True, disabled=st.session_state.data_df.empty):
			try:
				records = st.session_state.data_df.to_dict(orient="records")
				data = api_post_predict(records)
				items = data.get("items", [])
				st.session_state.last_predictions = items
				track("predictions_received", count=len(items))
				st.info("Predictions generated.")
			except Exception as e:
				st.error(f"Prediction error: {e}")

	if st.session_state.last_predictions:
		df_pred = pd.DataFrame(st.session_state.last_predictions)
		# Add risk bands for clarity
		thr = float(st.session_state.settings["risk_threshold"])  # base threshold for at_risk
		high_thr = max(0.8, min(1.0, thr + 0.2))
		def _band(score: float) -> str:
			if score >= high_thr:
				return "High"
			if score >= thr:
				return "Medium"
			return "Low"
		df_pred["risk_band"] = df_pred["risk_score"].apply(_band)
		# Flatten reasons and recommendations for CSV/table clarity
		def _flatten(value):
			if isinstance(value, list):
				return "; ".join([str(v) for v in value])
			return value
		if "reasons" in df_pred.columns:
			df_pred["reasons_text"] = df_pred["reasons"].apply(_flatten)
		if "recommendations" in df_pred.columns:
			df_pred["recommendations_text"] = df_pred["recommendations"].apply(_flatten)

		st.markdown("### Results Table")
		cols = [c for c in ["student_id", "risk_score", "risk_label", "risk_band", "reasons_text", "recommendations_text"] if c in df_pred.columns]
		st.dataframe(df_pred[cols], use_container_width=True)

		# Per-student detailed view
		st.markdown("### Per-Student Details")
		for row in df_pred.sort_values("risk_score", ascending=False).to_dict(orient="records"):
			with st.expander(f"{row.get('student_id')} — Risk {row.get('risk_score'):.2f} ({row.get('risk_band')})"):
				st.write(f"Risk label: {row.get('risk_label')}")
				reasons = row.get("reasons") or []
				recs = row.get("recommendations") or []
				if reasons:
					st.write("Reasons:")
					for r in reasons:
						st.write(f"- {r}")
				if recs:
					st.write("Recommendations:")
					for r in recs:
						st.write(f"- {r}")

		# Summary metrics
		c1, c2, c3, c4 = st.columns(4)
		with c1:
			st.metric("Total", len(df_pred))
		with c2:
			st.metric("High Risk", int((df_pred["risk_band"] == "High").sum()))
		with c3:
			st.metric("Medium Risk", int((df_pred["risk_band"] == "Medium").sum()))
		with c4:
			st.metric("Low Risk", int((df_pred["risk_band"] == "Low").sum()))

		st.markdown("### Visualizations")
		colA, colB = st.columns(2)
		with colA:
			# Band counts bar chart
			band_counts = df_pred["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
			st.bar_chart(band_counts, use_container_width=True)
		with colB:
			# Risk score histogram (bins)
			bins = pd.cut(df_pred["risk_score"], bins=[0,0.2,0.4,0.6,0.8,1.0], include_lowest=True)
			hist = bins.value_counts().sort_index()
			# Convert interval index to strings for Streamlit/Altair compatibility
			df_hist = hist.rename_axis("bin").reset_index(name="count")
			df_hist["bin"] = df_hist["bin"].astype(str)
			st.bar_chart(df_hist.set_index("bin")["count"], use_container_width=True)

		# Top risk reasons
		all_reasons: List[str] = []
		if "reasons" in df_pred.columns:
			for row in df_pred["reasons"].tolist():
				if isinstance(row, list):
					all_reasons.extend([str(x) for x in row])
		if all_reasons:
			reason_counts = pd.Series(all_reasons).value_counts().head(10)
			st.markdown("### Top Risk Drivers")
			st.dataframe(reason_counts.rename_axis("reason").reset_index(name="count"), use_container_width=True)

		st.caption("Download predictions as CSV")
		export_cols = [c for c in ["student_id", "risk_score", "risk_label", "risk_band", "reasons_text", "recommendations_text"] if c in df_pred.columns]
		csv_pred = df_pred[export_cols].to_csv(index=False).encode("utf-8")
		st.download_button("Download Predictions", data=csv_pred, file_name="predictions.csv", mime="text/csv")

# -----------------------------
# Tab 3: Alerts
# -----------------------------
with T3:
	st.subheader("Alerts")
	min_risk = st.slider("Minimum risk score to display", 0.0, 1.0, float(st.session_state.settings["risk_threshold"]))
	if st.button("Refresh Alerts"):
		try:
			data = api_get_alerts()
			alerts = data.get("alerts", [])
			st.session_state.last_alerts = alerts
			track("alerts_received", count=len(alerts))
			st.success(f"Fetched {len(alerts)} alerts.")
		except Exception as e:
			st.error(f"Alerts error: {e}")

	alerts = [a for a in st.session_state.last_alerts if a.get("risk_score", 0.0) >= min_risk]
	if alerts:
		for a in alerts:
			with st.expander(f"{a.get('student_id')} — Risk {a.get('risk_score'):.2f}"):
				st.write(a.get("explanation", ""))
				st.write("Recommendations:")
				for r in a.get("recommendations", []):
					st.write(f"- {r}")
	else:
		st.info("No alerts to display.")

# -----------------------------
# Tab 4: Settings (duplicates sidebar for visibility)
# -----------------------------
with T4:
	st.subheader("Configuration")
	# JSON view in code block (white bg, black text)
	st.code(json.dumps(st.session_state.settings, indent=2), language="json")
	# Key/Value table
	cfg_items = [
		{"Setting": "API URL", "Value": st.session_state.settings["api_url"]},
		{"Setting": "Risk Threshold", "Value": st.session_state.settings["risk_threshold"]},
		{"Setting": "Model", "Value": st.session_state.settings["model"]},
	]
	st.table(pd.DataFrame(cfg_items))
	st.caption("Use the Controls sidebar to update settings.")

# -----------------------------
# Tab 5: Activity Log
# -----------------------------
with T5:
	st.subheader("Activity Log")
	if st.session_state.events:
		df_events = pd.DataFrame(st.session_state.events)
		st.dataframe(df_events, use_container_width=True)
		st.caption("Download activity log as CSV")
		csv_log = df_events.to_csv(index=False).encode("utf-8")
		st.download_button("Download Log", data=csv_log, file_name="activity_log.csv", mime="text/csv")
	else:
		st.info("No events recorded yet.")
