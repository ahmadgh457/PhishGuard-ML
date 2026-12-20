"""Local Flask application. URL strings are never opened or resolved."""
from functools import lru_cache
import joblib
import pandas as pd
from flask import Flask,render_template,request
from phishguard.config import ARTIFACTS
from phishguard.features import FEATURES,extract_features
from phishguard.evaluate import score

app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=32*1024

@lru_cache(maxsize=1)
def load_bundle():
    return joblib.load(ARTIFACTS/"model.joblib")  # Only load the trusted local project artifact.

@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"]="default-src 'self'; style-src 'self' 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Cache-Control"]="no-store"
    return response

@app.route("/",methods=["GET","POST"])
def home():
    result=None; error=None; url=""
    try:
        bundle=load_bundle()
        metadata={"count":len(FEATURES),"model":bundle["model_name"],"threshold":bundle["threshold"]}
    except FileNotFoundError:
        return render_template("index.html",result=None,error="Run python -m phishguard.train to create the model first.",url="",metadata=None),503
    if request.method=="POST":
        url=request.form.get("url","").strip()
        try:
            if len(url)>4096:
                raise ValueError("URL exceeds the 4,096-character demonstration limit.")
            features=extract_features(url)
            features_frame=pd.DataFrame([features],columns=FEATURES)
            risk=float(score(bundle["pipeline"],features_frame)[0])
            is_phish=risk>=bundle["threshold"]
            result={"is_phish":is_phish,"score":risk,"threshold":bundle["threshold"],
                    "width":100*risk,"threshold_width":min(100,100*bundle["threshold"]),
                    "features": [
                        ("Host length", features["host_length"]),
                        ("Longest component", features["longest_label"]),
                        ("Dots", features["host_dots"]),
                        ("Hyphens", features["host_hyphens"]),
                        ("IP address", "Yes" if features["ip_host"] else "No"),
                        ("Longest digit run", features["max_digit_run"]),
                    ]}
        except (ValueError,TypeError,UnicodeError) as exc:
            error=str(exc)
    return render_template("index.html",result=result,error=error,url=url,metadata=metadata)

if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000,debug=False)
