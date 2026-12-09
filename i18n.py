"""Hindi / English switch for HeartAI. Add more lines to TEXT as: English|Hindi"""
import html as H
import re
from functools import wraps

import streamlit as st

TEXT = """
Dashboard|डैशबोर्ड
Prediction|पूर्वानुमान
Analytics|विश्लेषण
How It Was Tested|परीक्षण कैसे हुआ
AI Assistant|एआई सहायक
Project Team|प्रोजेक्ट टीम
Services|सेवाएँ
System status|सिस्टम स्थिति
Best model|सर्वश्रेष्ठ मॉडल
Algorithms|एल्गोरिदम
Dataset|डेटासेट
Loaded|लोड हो गया
Not loaded|लोड नहीं हुआ
Not found|नहीं मिला
Unavailable|उपलब्ध नहीं
Installed|इंस्टॉल है
Ready|तैयार
Not set up|सेट नहीं है
HeartAI is an academic project.|HeartAI एक शैक्षणिक प्रोजेक्ट है।
Its output is not a medical diagnosis.|इसका परिणाम चिकित्सीय निदान नहीं है।
Academic Project Portal | Department of Computer Science|शैक्षणिक प्रोजेक्ट पोर्टल | कंप्यूटर विज्ञान विभाग
CSJM University, Kanpur|सीएसजेएम विश्वविद्यालय, कानपुर
HeartAI Cardiac Risk Assessment Portal|HeartAI हृदय जोखिम आकलन पोर्टल
Machine-learning based cardiovascular screening · Multi-algorithm comparison · Explainable AI|मशीन लर्निंग आधारित हृदय जाँच · एल्गोरिदम तुलना · व्याख्या योग्य एआई
AI-assisted cardiac risk screening|एआई सहायित हृदय जोखिम जाँच
Cardiac Risk Assessment — Multi-Algorithm Platform|हृदय जोखिम आकलन — बहु-एल्गोरिदम मंच
Model overview|मॉडल का सारांश
Algorithm comparison|एल्गोरिदम तुलना
System readiness|सिस्टम की तैयारी
Input features|इनपुट विशेषताएँ
Algorithms compared|तुलना किए गए एल्गोरिदम
Training samples|प्रशिक्षण नमूने
Test records|परीक्षण रिकॉर्ड
Cardiac Risk Prediction|हृदय जोखिम पूर्वानुमान
Patient parameters|रोगी के मान
Patient name|रोगी का नाम
Age (years)|आयु (वर्ष)
Blood pressure (mmHg)|रक्तचाप (mmHg)
Cholesterol (mg/dL)|कोलेस्ट्रॉल (mg/dL)
BMI (kg/m²)|बीएमआई (kg/m²)
Fasting glucose (mg/dL)|खाली पेट ग्लूकोज़ (mg/dL)
Age|आयु
Blood pressure|रक्तचाप
Cholesterol|कोलेस्ट्रॉल
BMI|बीएमआई
Glucose|ग्लूकोज़
Run cardiac risk analysis|हृदय जोखिम विश्लेषण चलाएँ
Final result: Class 1 predicted|अंतिम परिणाम: वर्ग 1 का अनुमान
Final result: Class 0 predicted|अंतिम परिणाम: वर्ग 0 का अनुमान
The best-performing algorithm assigns the entered values to the positive class (heart_disease = 1). This is a screening output from a machine-learning model, not a diagnosis.|सर्वश्रेष्ठ एल्गोरिदम ने इन मानों को धनात्मक वर्ग (heart_disease = 1) में रखा है। यह मशीन लर्निंग मॉडल की जाँच है, निदान नहीं।
The best-performing algorithm assigns the entered values to the negative class (heart_disease = 0). This is a screening output from a machine-learning model and does not rule out heart disease.|सर्वश्रेष्ठ एल्गोरिदम ने इन मानों को ऋणात्मक वर्ग (heart_disease = 0) में रखा है। इससे हृदय रोग की संभावना खारिज नहीं होती।
Screening output, not a diagnosis|केवल जाँच परिणाम, निदान नहीं
Predicted class|अनुमानित वर्ग
Class 1 probability|वर्ग 1 की संभावना
Class 0 probability|वर्ग 0 की संभावना
Final model|अंतिम मॉडल
All algorithms on this input|इस इनपुट पर सभी एल्गोरिदम
Result visualisation|परिणाम के चार्ट
Explainable AI (SHAP)|व्याख्या योग्य एआई (SHAP)
Input summary|इनपुट सारांश
Patient report (PDF)|रोगी रिपोर्ट (PDF)
Download patient report (PDF)|रोगी रिपोर्ट डाउनलोड करें (PDF)
Download this result (CSV)|यह परिणाम डाउनलोड करें (CSV)
Model Analytics|मॉडल विश्लेषण
Best model performance|सर्वश्रेष्ठ मॉडल का प्रदर्शन
Model card|मॉडल कार्ड
Session history|सत्र इतिहास
Accuracy|सटीकता (Accuracy)
Algorithm|एल्गोरिदम
Status|स्थिति
Feature|विशेषता
HeartAI Health Assistant|HeartAI स्वास्थ्य सहायक
Clear Chat|चैट साफ़ करें
Ask HeartAI about heart health...|हृदय स्वास्थ्य के बारे में पूछें...
HeartAI is thinking...|HeartAI सोच रहा है...
Developed by|निर्माता
Project guide|प्रोजेक्ट मार्गदर्शक
Medical disclaimer:|चिकित्सीय अस्वीकरण:
HeartAI is an academic machine-learning project. It is not a certified medical device and cannot diagnose heart disease. Do not use this result to start, stop, or change medication. Seek medical advice for health concerns.|HeartAI एक शैक्षणिक प्रोजेक्ट है। यह प्रमाणित चिकित्सा उपकरण नहीं है और हृदय रोग का निदान नहीं कर सकता। इस परिणाम के आधार पर दवा शुरू, बंद या बदलें नहीं। स्वास्थ्य समस्या के लिए डॉक्टर से सलाह लें।
⚠️ **This may be a medical emergency.** If you are experiencing severe or new chest pain, severe breathing difficulty, fainting, or symptoms that may indicate a cardiac emergency, seek emergency medical care immediately (112 in India). HeartAI cannot diagnose or treat emergencies.|⚠️ **यह चिकित्सीय आपातस्थिति हो सकती है।** यदि सीने में तेज या नया दर्द, साँस लेने में बहुत कठिनाई या बेहोशी हो, तो तुरंत आपातकालीन सहायता लें (भारत में 112)। HeartAI आपातस्थिति का निदान या इलाज नहीं कर सकता।
"""
HI = dict(line.rsplit("|", 1) for line in TEXT.strip().splitlines()
          if not line.startswith("Academic Project Portal"))
HI["Academic Project Portal | Department of Computer Science"] = (
    "शैक्षणिक प्रोजेक्ट पोर्टल | कंप्यूटर विज्ञान विभाग")


def hindi():
    return st.session_state.get("lang") == "हिन्दी"


def tr(value):
    if not hindi() or not isinstance(value, str):
        return value
    return HI.get(" ".join(value.split()), value)


def _html(markup):
    if not hindi() or not isinstance(markup, str):
        return markup
    if "<" not in markup:
        return tr(markup)

    def node(match):
        raw = match.group(1)
        plain = " ".join(H.unescape(raw).split())
        return ">" + (H.escape(HI[plain]) if plain in HI else raw) + "<"

    return re.sub(r">([^<>]+)<", node, markup)


def _figure(fig):
    if not hindi():
        return fig
    if fig.layout.title.text:
        fig.layout.title.text = tr(fig.layout.title.text)
    for trace in fig.data:
        for attr in ("x", "y"):
            values = getattr(trace, attr, None)
            if values is not None:
                setattr(trace, attr, [tr(v) for v in values])
    return fig


def _wrap(name, convert=tr, keep=False, options=False):
    original = getattr(st, name)

    @wraps(original)
    def inner(first, *args, **kwargs):
        if keep:  # keep the entered value when the language changes
            key = kwargs.setdefault("key", f"i18n_{first}")
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
                kwargs.pop("value", None)
        if options:
            fmt = kwargs.get("format_func", str)
            kwargs["format_func"] = lambda v: tr(fmt(v))
        if name == "tabs":
            first = [tr(v) for v in first]
        else:
            first = convert(first)
        if "placeholder" in kwargs:
            kwargs["placeholder"] = tr(kwargs["placeholder"])
        return original(first, *args, **kwargs)

    setattr(st, name, inner)


def install():
    if getattr(st, "_i18n_done", False):
        return
    for name in ("subheader", "caption", "button", "form_submit_button",
                 "download_button", "expander", "spinner", "chat_input", "tabs"):
        _wrap(name)
    _wrap("markdown", _html)
    _wrap("plotly_chart", _figure)
    for name in ("slider", "text_input"):
        _wrap(name, keep=True)
    for name in ("radio", "selectbox"):
        _wrap(name, keep=True, options=True)
    st._i18n_done = True


def reply_rule():
    return ("Reply in simple Hindi (Devanagari script)." if hindi()
            else "Reply in the language of the user's question.")