from flask import Flask, request, jsonify
from flask_cors import CORS
import re
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)
CORS(app)

# 1. Real-time Lightweight NLP Model (Server start hote hi 0.2 sec mein train ho jayega)
EMAIL_SAMPLES = [
    ("Urgent: Your bank account has been suspended. Click here to verify your password and KYC immediately.", 1),
    ("Dear customer, unusual login detected on your HDFC NetBanking. Update PAN details within 24 hours or account locked.", 1),
    ("Congratulations! You won a lottery prize of Rs 50,00,000. Share your OTP and bank details now to claim.", 1),
    ("Security Alert: Your PayPal account is limited. Sign in at http://paypal-secure-verify.xyz to confirm identity.", 1),
    ("Your Netflix payment failed. Update credit card information immediately to avoid suspension.", 1),
    ("Final warning: Your SBI YONO KYC is expired. Click link to update Aadhaar and password.", 1),
    ("Action required: Office 365 password expires today. Login here to keep your current password.", 1),
    ("Hi team, please find attached the minutes from today's sprint review. Let me know your feedback before Thursday.", 0),
    ("Hello Abhay, your GitHub pull request has been merged into the main branch. Thanks for contributing!", 0),
    ("Reminder: Project presentation is scheduled tomorrow at 10 AM in Lab 3. Bring your laptop.", 0),
    ("Your Amazon order #402-8839201 has been shipped and will arrive by Friday.", 0),
    ("Hi Mom, reached college safely. Will call you back after evening classes.", 0),
    ("Monthly invoice for your cloud hosting subscription is attached for your records.", 0),
    ("Thank you for registering for the coding workshop. Your seat is confirmed.", 0),
]

URL_SAMPLES = [
    ("http://192.168.1.45/secure-login.paypal.com.verify-account.xyz/auth", 1),
    ("http://hdfc-kyc-verify-alert.com/netbanking/login.php", 1),
    ("http://update-sbi-yono-banking.online/signin?user=verify", 1),
    ("http://apple-id-locked-support.top/recover/password", 1),
    ("http://free-iphone-winner-claim.tk/otp-verify", 1),
    ("https://paypa1-security-check.club/login/confirm", 1),
    ("http://amazon-account-suspended.info/update-card", 1),
    ("https://github.com/scikit-learn/scikit-learn", 0),
    ("https://www.google.com/search?q=machine+learning", 0),
    ("https://www.microsoft.com/en-in/windows", 0),
    ("https://stackoverflow.com/questions/tagged/python", 0),
    ("https://www.hdfcbank.com/personal/ways-to-bank", 0),
    ("https://www.amazon.in/gp/css/homepage.html", 0),
    ("https://en.wikipedia.org/wiki/Phishing", 0),
]

email_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
X_email = email_vec.fit_transform([x[0] for x in EMAIL_SAMPLES])
y_email = [x[1] for x in EMAIL_SAMPLES]
email_clf = LogisticRegression().fit(X_email, y_email)

url_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
X_url = url_vec.fit_transform([x[0] for x in URL_SAMPLES])
y_url = [x[1] for x in URL_SAMPLES]
url_clf = LogisticRegression().fit(X_url, y_url)

print("✅ Hybrid NLP + URL Threat Engine Ready!")

TRUSTED_DOMAINS = {
    'github.com', 'google.com', 'microsoft.com', 'apple.com', 'amazon.in', 'amazon.com',
    'stackoverflow.com', 'wikipedia.org', 'linkedin.com', 'youtube.com', 'hdfcbank.com',
    'onlinesbi.sbi', 'icicibank.com', 'python.org', 'scikit-learn.org'
}

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json(force=True)
        mode = data.get('mode', 'email')
        content = data.get('content', '').strip()

        if not content:
            return jsonify({'error': 'Please enter some text or URL first!'}), 400

        lower = content.lower()
        signals = []

        # ================= EMAIL ANALYZER =================
        if mode == 'email':
            ml_prob = float(email_clf.predict_proba(email_vec.transform([content]))[0][1]) * 100
            score = ml_prob * 0.45

            phish_keywords = [
                'urgent', 'verify', 'suspended', 'password', 'click here', 'kyc',
                'pan', 'otp', 'lottery', 'won', 'locked', 'immediately', 'account limited',
                'update card', 'credit card', 'bank details', 'unusual login', 'action required'
            ]
            matched_kw = [kw for kw in phish_keywords if kw in lower]

            if matched_kw:
                score += min(48, len(matched_kw) * 14)
                for kw in matched_kw[:4]:
                    signals.append(f'Urgency/Risk Token: "{kw}"')

            if 'http://' in lower:
                score += 22
                signals.append('Unencrypted HTTP Link in Body')
            elif 'https://' in lower:
                urls = re.findall(r'https://([^/\s]+)', lower)
                if any(not any(td in u for td in TRUSTED_DOMAINS) for u in urls):
                    score += 14
                    signals.append('External Unverified Domain Link')
                else:
                    score -= 18
                    signals.append('Verified Trusted Domain Link')

            if '@' in content and ('github.com' in lower or 'sprint' in lower or 'meeting' in lower):
                score -= 15

            final_score = round(min(99.2, max(1.8, score)), 1)
            is_phish = 1 if final_score >= 50.0 else 0

            if not signals:
                signals = ['Clean Conversational Tone', 'No Credential Harvesting Tokens'] if not is_phish else ['High TF-IDF Phishing Similarity']

            return jsonify({
                'is_phishing': is_phish,
                'probability': final_score,
                'source': 'Hybrid TF-IDF NLP + Lexical Threat Engine',
                'signals': signals
            })

        # ================= URL ANALYZER =================
        elif mode == 'url':
            parse_target = content if content.startswith(('http://', 'https://')) else 'http://' + content
            parsed = urlparse(parse_target)
            domain = parsed.netloc.split(':')[0].lower()
            clean_domain = domain[4:] if domain.startswith('www.') else domain

            ml_prob = float(url_clf.predict_proba(url_vec.transform([content]))[0][1]) * 100
            score = ml_prob * 0.40

            # Trusted domain check
            if any(clean_domain == td or clean_domain.endswith('.' + td) for td in TRUSTED_DOMAINS):
                score = 2.4
                signals.append(f'Verified Domain: {clean_domain}')
                if content.startswith('https://'):
                    signals.append('Valid HTTPS Protocol')
                signals.append('Zero Lexical Anomalies')
            else:
                if content.startswith('http://'):
                    score += 26
                    signals.append('Insecure HTTP (No SSL)')
                elif content.startswith('https://'):
                    signals.append('HTTPS Present')

                if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', domain):
                    score += 42
                    signals.append('Raw IP Address Host')

                if '@' in content:
                    score += 30
                    signals.append('@ Symbol Redirection Trick')

                parts = [p for p in domain.split('.') if p]
                if len(parts) >= 4:
                    score += 22
                    signals.append(f'Excessive Subdomains ({len(parts) - 2})')

                suspicious_tlds = ('.xyz', '.top', '.club', '.online', '.site', '.info', '.tk', '.ml', '.ga', '.cf', '.gq', '.work', '.click')
                if any(domain.endswith(tld) for tld in suspicious_tlds):
                    score += 25
                    signals.append('High-Risk Suspicious TLD')

                brands = ['paypal', 'hdfc', 'sbi', 'icici', 'apple', 'microsoft', 'google', 'amazon', 'netflix', 'paytm', 'paypa1', 'g00gle']
                if any(b in domain for b in brands):
                    score += 28
                    signals.append('Brand Spoofing in Domain')

                auth_words = ['login', 'verify', 'secure', 'update', 'kyc', 'banking', 'signin', 'confirm', 'account', 'password']
                if any(w in lower for w in auth_words):
                    score += 18
                    signals.append('Credential Harvesting Keyword')

                if len(content) > 70:
                    score += 12
                    signals.append(f'Abnormal URL Length ({len(content)} chars)')

            final_score = round(min(99.4, max(1.5, score)), 1)
            is_phish = 1 if final_score >= 50.0 else 0

            if not signals:
                signals = ['Standard Domain Structure', 'Clean Lexical Profile']

            return jsonify({
                'is_phishing': is_phish,
                'probability': final_score,
                'source': 'Char N-Gram TF-IDF + Structural URL Analyzer',
                'signals': signals
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)