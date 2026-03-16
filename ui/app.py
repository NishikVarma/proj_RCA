"""
ui/app.py — RCA Complaint Router
4 tabs:
  1. Company Onboarding  – upload CSV, pick columns, train
  2. Single Prediction   – paste complaint, get department routing
  3. Bulk CSV Upload     – upload complaints CSV, download routed results
  4. Analytics           – trends, company risk, state heatmap, batch charts
"""

import io
import time
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import streamlit as st
from pathlib import Path

API_BASE   = "http://localhost:8000"
DATA_DIR   = Path("data")

st.set_page_config(page_title="RCA Complaint Router", page_icon="🏢", layout="wide")
st.title("🏢 RCA Complaint Router")
st.caption("Upload your company's complaint data → train → route every complaint to the right department")

# ── API health ────────────────────────────────────────────────────────────────
def api_alive():
    try:
        return requests.get(f"{API_BASE}/", timeout=3).status_code == 200
    except Exception:
        return False

if not api_alive():
    st.error("⚠️ API not reachable at `http://localhost:8000`. Start it with:\n```\nuvicorn api.main:app --reload\n```")
    st.stop()

# ── Model status banner ───────────────────────────────────────────────────────
status    = requests.get(f"{API_BASE}/status", timeout=5).json()
state     = status.get("state", "idle")
trained_on = status.get('trained_on', 'N/A')
trained_str = f"{trained_on:,}" if isinstance(trained_on, int) else str(trained_on)

if state == "ready":
    st.success(f"✅ Model ready — {status.get('num_classes')} departments | "
               f"Val accuracy: {status.get('val_accuracy', 'N/A')} | "
               f"Trained on {trained_str} complaints")
elif state == "training":
    st.warning(f"⏳ Training in progress: {status.get('message', '')}")
elif state == "error":
    st.error(f"❌ Training error: {status.get('message', '')}")
else:
    st.info("ℹ️ No model trained yet. Go to **Company Onboarding** to get started.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🏗️ Company Onboarding", "🧠 Single Prediction", "📂 Bulk CSV Upload", "📊 Analytics"]
)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Company Onboarding
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Train the model on your company's complaint data")
    st.markdown(
        "Upload a CSV with past complaints tagged with which department handled them. "
        "The system learns to route new complaints automatically."
    )

    st.markdown("#### Step 1 — Upload your CSV")
    uploaded = st.file_uploader("Upload complaints CSV", type=["csv"], key="onboard_upload")

    if uploaded:
        col_resp = requests.post(
            f"{API_BASE}/columns",
            files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
            timeout=30,
        )
        if col_resp.status_code != 200:
            st.error(f"Failed to read CSV: {col_resp.text}")
        else:
            col_data = col_resp.json()
            columns  = col_data["columns"]
            preview  = pd.DataFrame(col_data["preview"])

            st.markdown("**Preview (first 5 rows):**")
            st.dataframe(preview, use_container_width=True)

            st.markdown("#### Step 2 — Select columns")
            c1, c2 = st.columns(2)
            with c1:
                text_col  = st.selectbox("Complaint text column", options=columns, index=0)
            with c2:
                label_col = st.selectbox("Department / label column", options=columns,
                                         index=min(1, len(columns)-1))

            if label_col:
                sample_vals = preview[label_col].dropna().unique().tolist()
                st.caption(f"Sample values: {', '.join(str(v) for v in sample_vals[:6])}")

            st.markdown("#### Step 3 — Training settings")
            c3, c4 = st.columns(2)
            with c3:
                top_n  = st.slider("Max departments", 5, 50, 20)
            with c4:
                epochs = st.slider("Epochs", 5, 50, 30)

            st.markdown("#### Step 4 — Train")
            if st.button("🚀 Start Training", type="primary"):
                uploaded.seek(0)
                resp = requests.post(
                    f"{API_BASE}/onboard",
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                    data={"text_col": text_col, "label_col": label_col,
                          "top_n": top_n, "epochs": epochs},
                    timeout=30,
                )
                if resp.status_code == 200:
                    st.success("Training started!")
                    progress_bar = st.progress(0)
                    status_text  = st.empty()

                    for _ in range(600):
                        time.sleep(3)
                        s   = requests.get(f"{API_BASE}/status", timeout=5).json()
                        msg = s.get("message", "")
                        status_text.info(f"⏳ {msg}")

                        if "epoch" in msg.lower():
                            try:
                                frac = msg.split()[2].split("/")
                                progress_bar.progress(int(frac[0]) / int(frac[1]))
                            except Exception:
                                pass

                        if s.get("state") == "ready":
                            progress_bar.progress(1.0)
                            status_text.success(
                                f"✅ Done! Val accuracy: {s.get('val_accuracy')} | "
                                f"Departments: {len(s.get('departments', []))}"
                            )
                            st.balloons()
                            st.rerun()
                            break
                        elif s.get("state") == "error":
                            status_text.error(f"❌ {s.get('message')}")
                            break
                else:
                    st.error(f"Failed: {resp.text}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Single Prediction
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Route a single complaint")

    if state != "ready":
        st.warning("Train a model first in the **Company Onboarding** tab.")
    else:
        with st.expander("📋 Departments this model can route to"):
            depts_resp = requests.get(f"{API_BASE}/departments", timeout=5).json()
            for d in depts_resp.get("departments", []):
                st.markdown(f"- {d}")

        complaint_text = st.text_area(
            "Paste the customer complaint here", height=180,
            placeholder="e.g. I have been charged twice for the same order and no one has responded.",
        )
        extract_ner = st.checkbox("Extract named entities (NER)", value=True)

        if st.button("🔮 Route Complaint", type="primary", disabled=not complaint_text.strip()):
            with st.spinner("Analyzing ..."):
                resp = requests.post(
                    f"{API_BASE}/predict",
                    json={"text": complaint_text, "extract_ner": extract_ner},
                    timeout=60,
                )
            if resp.status_code != 200:
                st.error(f"Error: {resp.text}")
            else:
                data = resp.json()
                st.divider()

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Route to Department", data["predicted_root_cause"])
                c2.metric("Confidence", f"{data['confidence_score']*100:.1f}%")
                c3.metric("Low Confidence?", "Yes ⚠️" if data["low_confidence"] else "No ✅")
                c4.metric("Prediction Source", data.get("source", "mlp").replace("_", " ").title())

                if data["low_confidence"] and data.get("keywords"):
                    st.warning(f"**Fallback keywords:** {', '.join(data['keywords'])}")

                if extract_ner and data.get("ner_entities"):
                    st.subheader("Extracted Entities")
                    ner_df = pd.DataFrame(
                        [(k, ", ".join(v)) for k, v in data["ner_entities"].items()],
                        columns=["Entity Type", "Values"],
                    )
                    st.dataframe(ner_df, use_container_width=True)

                with st.expander("Cleaned text (what the model saw)"):
                    st.write(data["cleaned_text"])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Bulk CSV Upload
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Route a batch of complaints")

    if state != "ready":
        st.warning("Train a model first in the **Company Onboarding** tab.")
    else:
        bulk_file = st.file_uploader("Upload CSV", type=["csv"], key="bulk_upload")

        if bulk_file:
            preview_df = pd.read_csv(bulk_file, nrows=5)
            st.dataframe(preview_df, use_container_width=True)

            bulk_text_col = st.selectbox(
                "Which column contains the complaint text?",
                options=list(preview_df.columns),
            )

            if st.button("🚀 Route All Complaints", type="primary"):
                bulk_file.seek(0)
                with st.spinner("Processing ..."):
                    resp = requests.post(
                        f"{API_BASE}/upload",
                        files={"file": (bulk_file.name, bulk_file.getvalue(), "text/csv")},
                        data={"text_col": bulk_text_col},
                        timeout=600,
                    )
                if resp.status_code != 200:
                    st.error(f"Error: {resp.text}")
                else:
                    summary = resp.json()
                    st.success(f"✅ Routed **{summary['rows_processed']:,}** complaints.")

                    c1, c2 = st.columns(2)
                    c1.metric("Low Confidence", summary["low_confidence_count"])
                    c2.metric("Departments Found",
                              len(summary.get("department_counts", {})))

                    vc  = summary["department_counts"]
                    fig, ax = plt.subplots(figsize=(10, 4))
                    lbls = sorted(vc, key=vc.get, reverse=True)
                    ax.bar(lbls, [vc[l] for l in lbls], color="#4F8EF7")
                    ax.set_title("Complaints Routed per Department")
                    ax.set_ylabel("Count")
                    plt.xticks(rotation=45, ha="right", fontsize=8)
                    plt.tight_layout()
                    st.pyplot(fig)

                    dl = requests.get(f"{API_BASE}/download", timeout=30)
                    if dl.status_code == 200:
                        st.download_button("⬇️ Download Routed Results CSV",
                                           data=dl.content,
                                           file_name="routed_complaints.csv",
                                           mime="text/csv")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Analytics
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Analytics")

    analytics_tab1, analytics_tab2, analytics_tab3, analytics_tab4 = st.tabs(
        ["📈 Complaint Trends", "🏢 Company Risk", "🗺️ State Heatmap", "📋 Batch Results"]
    )

    # ── Trends ────────────────────────────────────────────────────────────────
    with analytics_tab1:
        st.markdown("**Monthly complaint volume by issue category**")
        trends_path = DATA_DIR / "issue_trends.csv"
        if not trends_path.exists():
            st.info("Run `python data/prepare_analytics.py` to generate trends data.")
        else:
            trends = pd.read_csv(trends_path)
            all_issues = sorted(trends["Issue"].dropna().unique().tolist())
            selected   = st.multiselect("Filter by issue", all_issues,
                                        default=all_issues[:5])
            if selected:
                filtered = trends[trends["Issue"].isin(selected)]
                fig, ax  = plt.subplots(figsize=(12, 5))
                for issue in selected:
                    d = filtered[filtered["Issue"] == issue].sort_values("year_month")
                    ax.plot(d["year_month"], d["count"], label=issue, linewidth=1.5)
                ax.set_title("Monthly Complaint Volume by Issue")
                ax.set_xlabel("Month")
                ax.set_ylabel("Complaints")
                step = max(1, len(filtered["year_month"].unique()) // 12)
                ticks = sorted(filtered["year_month"].unique())[::step]
                ax.set_xticks(range(0, len(ticks)*step, step))
                ax.set_xticklabels(ticks, rotation=45, ha="right", fontsize=7)
                ax.legend(fontsize=7, loc="upper left")
                plt.tight_layout()
                st.pyplot(fig)

    # ── Company Risk ──────────────────────────────────────────────────────────
    with analytics_tab2:
        st.markdown("**Company risk profile — complaint volume, timeliness, dispute rate**")
        risk_path = DATA_DIR / "company_risk.csv"
        if not risk_path.exists():
            st.info("Run `python data/prepare_analytics.py` to generate company risk data.")
        else:
            risk = pd.read_csv(risk_path)

            search = st.text_input("Search company name", placeholder="e.g. Equifax")
            if search:
                risk = risk[risk["Company"].str.contains(search, case=False, na=False)]

            top_companies = (risk.groupby("Company")["complaint_count"]
                             .sum().nlargest(20).index.tolist())
            risk_top = risk[risk["Company"].isin(top_companies)]

            pivot = risk_top.pivot_table(
                index="Company", values="complaint_count", aggfunc="sum"
            ).sort_values("complaint_count", ascending=False)

            fig, ax = plt.subplots(figsize=(10, 5))
            pivot.plot(kind="bar", ax=ax, color="#EF4444", legend=False)
            ax.set_title("Top Companies by Complaint Volume")
            ax.set_ylabel("Total Complaints")
            plt.xticks(rotation=45, ha="right", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)

            st.markdown("**Timeliness & dispute rates (top companies)**")
            summary = (risk_top.groupby("Company")
                       .agg(total_complaints=("complaint_count","sum"),
                            avg_timely_pct=("timely_pct","mean"),
                            avg_disputed_pct=("disputed_pct","mean"))
                       .sort_values("total_complaints", ascending=False)
                       .reset_index())
            summary["avg_timely_pct"]   = summary["avg_timely_pct"].round(1)
            summary["avg_disputed_pct"] = summary["avg_disputed_pct"].round(1)
            st.dataframe(summary, use_container_width=True)

    # ── State Heatmap ─────────────────────────────────────────────────────────
    with analytics_tab3:
        st.markdown("**Complaint volume by US state**")
        state_path = DATA_DIR / "state_heatmap.csv"
        if not state_path.exists():
            st.info("Run `python data/prepare_analytics.py` to generate state data.")
        else:
            state_df = pd.read_csv(state_path)
            state_totals = (state_df.groupby("State")["count"]
                            .sum().reset_index()
                            .sort_values("count", ascending=False))

            fig, ax = plt.subplots(figsize=(14, 5))
            ax.bar(state_totals["State"], state_totals["count"], color="#8B5CF6")
            ax.set_title("Total Complaints by State")
            ax.set_xlabel("State")
            ax.set_ylabel("Complaints")
            plt.xticks(rotation=90, fontsize=7)
            plt.tight_layout()
            st.pyplot(fig)

            issue_filter = st.selectbox(
                "Drill down by issue",
                options=["All"] + sorted(state_df["Issue"].unique().tolist()),
            )
            if issue_filter != "All":
                filtered = state_df[state_df["Issue"] == issue_filter]
                filtered = filtered.sort_values("count", ascending=False)
                fig2, ax2 = plt.subplots(figsize=(14, 4))
                ax2.bar(filtered["State"], filtered["count"], color="#F59E0B")
                ax2.set_title(f"Complaints by State — {issue_filter}")
                plt.xticks(rotation=90, fontsize=7)
                plt.tight_layout()
                st.pyplot(fig2)

    # ── Batch Results ─────────────────────────────────────────────────────────
    with analytics_tab4:
        st.markdown("**Charts from the most recent bulk prediction run**")
        if st.button("🔄 Load Latest Batch Results"):
            dl = requests.get(f"{API_BASE}/download", timeout=30)
            if dl.status_code == 404:
                st.warning("No batch results yet. Run a bulk upload first.")
            else:
                st.session_state["analytics_df"] = pd.read_csv(io.BytesIO(dl.content))

        if "analytics_df" in st.session_state:
            df = st.session_state["analytics_df"]
            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Department Distribution**")
                vc  = df["predicted_root_cause"].value_counts()
                fig, ax = plt.subplots(figsize=(7, 5))
                vc.plot(kind="bar", ax=ax, color="#4F8EF7", edgecolor="white")
                ax.set_ylabel("Count")
                plt.xticks(rotation=45, ha="right", fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)

            with c2:
                st.markdown("**Confidence Distribution**")
                fig2, ax2 = plt.subplots(figsize=(7, 5))
                ax2.hist(df["confidence_score"].dropna(), bins=30,
                         color="#22C55E", edgecolor="white")
                ax2.axvline(0.35, color="red", linestyle="--", label="Threshold (0.35)")
                ax2.set_xlabel("Confidence")
                ax2.set_ylabel("Count")
                ax2.legend()
                plt.tight_layout()
                st.pyplot(fig2)

            st.dataframe(df.head(100), use_container_width=True)
            st.caption(f"Showing first 100 of {len(df):,} rows.")