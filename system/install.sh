#!/bin/bash
# Installs the USB recovery service and the webcam rule.
# Run: sudo system/install.sh        Undo: sudo system/install.sh remove
set -e

if [ "$(id -u)" -ne 0 ]; then
    echo "Run this with sudo."
    exit 1
fi

cd "$(dirname "$0")"

if [ "$1" = "remove" ]; then
    systemctl disable --now jarvis-usb-recover.service || true
    rm -f /usr/local/sbin/jarvis-usb-recover \
        /etc/systemd/system/jarvis-usb-recover.service \
        /etc/udev/rules.d/99-jarvis-webcam.rules
    systemctl daemon-reload
    udevadm control --reload
    echo "Removed."
    exit 0
fi

install -m 755 usb-recover.sh /usr/local/sbin/jarvis-usb-recover
install -m 644 jarvis-usb-recover.service /etc/systemd/system/
install -m 644 99-jarvis-webcam.rules /etc/udev/rules.d/

udevadm control --reload
systemctl daemon-reload
systemctl enable jarvis-usb-recover.service
systemctl restart jarvis-usb-recover.service

echo "Installed. Log: journalctl -u jarvis-usb-recover"
