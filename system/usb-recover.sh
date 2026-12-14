#!/bin/bash
# Restarts the Jetson's USB controller when it has crashed (kernel log:
# "xHCI host controller not responding, assume dead"). Without this,
# every USB device stays gone until a reboot.
#
# The Orin Nano developer kit has a USB hub and Bluetooth built in, so
# a controller without a single device has crashed.

CONTROLLER=3610000.usb
DRIVER=/sys/bus/platform/drivers/tegra-xusb
DEVICES=/sys/bus/platform/devices/$CONTROLLER

has_devices() {
    # e.g. usb1/1-2; interfaces (1-0:1.0) belong to the root hubs.
    compgen -G "$DEVICES/usb*/[0-9]-[0-9]" > /dev/null
}

delay=5

while true; do

    sleep 1

    if has_devices; then
        delay=5
        continue
    fi

    # Not a moment of devices being re-detected?
    sleep 1
    has_devices && continue

    echo "USB controller has no devices, restarting it"

    [ -e "$DRIVER/$CONTROLLER" ] && echo "$CONTROLLER" > "$DRIVER/unbind"
    sleep 0.5
    echo "$CONTROLLER" > "$DRIVER/bind"

    sleep "$delay"

    if has_devices; then
        echo "USB devices are back"
    else
        echo "Still no USB devices"
        # Don't hammer a controller that can't be restarted.
        delay=$(( delay * 2 > 60 ? 60 : delay * 2 ))
    fi
done
