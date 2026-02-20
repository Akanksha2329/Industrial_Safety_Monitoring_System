import smtplib
from email.message import EmailMessage
import os

EMAIL_SENDER = "ppekitviolationalerts@gmail.com"
EMAIL_PASSWORD = "zuawqthjmexygzuw"
EMAIL_RECEIVER = "harshitcse70@gmail.com"


def send_email_alert(safety, alert_level, image_path):
    msg = EmailMessage()
    msg["Subject"] = f"PPE ALERT: {alert_level} ({safety}%)"
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER

    msg.set_content(f"""
PPE SAFETY ALERT

Alert Level : {alert_level}
Safety Score: {safety}%

Please take immediate action.

— Automated PPE Monitoring System
""")

    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            img_data = f.read()
            img_name = os.path.basename(image_path)

        msg.add_attachment(
            img_data,
            maintype="image",
            subtype="jpeg",
            filename=img_name
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
        smtp.send_message(msg)
