def get_alert_level(safety):
    if safety == 100:
        return "OK"
    elif safety >= 60:
        return "WARNING"
    else:
        return "CRITICAL"
