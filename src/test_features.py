from features import extract_features

url = "http://secure-login-paypal.verify-account.example/login"
features = extract_features(url)

for key, value in features.items():
    print(f"{key}: {value}")