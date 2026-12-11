#!/bin/bash
# One-time root setup: the Jetson has no RTC battery and no network, so it boots at 1970.
#  - at boot: restore the last saved time (never 1970 again; behind by however long it was off)
#  - every 5 min and at shutdown: save the time
#  - uncertainty_aware may set the exact time without a password, only through hipexo-clock-set <epoch>
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }

install -d -m 755 /var/lib/hipexo-clock

cat > /usr/local/sbin/hipexo-clock-save <<'EOF'
#!/bin/sh
# Save the time, unless the clock is still unset (before 2026).
now=$(date +%s)
[ "$now" -gt 1767225600 ] && echo "$now" > /var/lib/hipexo-clock/last.tmp && mv /var/lib/hipexo-clock/last.tmp /var/lib/hipexo-clock/last
exit 0
EOF

cat > /usr/local/sbin/hipexo-clock-restore <<'EOF'
#!/bin/sh
# At boot: move the clock forward to the last saved time; never backward.
saved=$(cat /var/lib/hipexo-clock/last 2>/dev/null || echo 0)
case "$saved" in ''|*[!0-9]*) saved=0 ;; esac
[ "$saved" -gt "$(date +%s)" ] && date -s "@$saved" > /dev/null
exit 0
EOF

cat > /usr/local/sbin/hipexo-clock-set <<'EOF'
#!/bin/sh
# hipexo-clock-set <unix epoch>: set the exact time (sent by the laptop), write the RTC, save it.
case "${1:-}" in ''|*[!0-9]*) echo "usage: hipexo-clock-set <epoch seconds>" >&2; exit 2 ;; esac
[ "$1" -gt 1767225600 ] && [ "$1" -lt 4102444800 ] || { echo "epoch out of range (2026..2100)" >&2; exit 2; }
date -s "@$1" > /dev/null
hwclock -w 2>/dev/null || true
/usr/local/sbin/hipexo-clock-save
date
EOF
chmod 755 /usr/local/sbin/hipexo-clock-save /usr/local/sbin/hipexo-clock-restore /usr/local/sbin/hipexo-clock-set

cat > /etc/systemd/system/hipexo-clock.service <<'EOF'
[Unit]
Description=Restore the last saved time at boot, save it at shutdown (no RTC battery)
DefaultDependencies=no
After=local-fs.target
Before=sysinit.target shutdown.target
Conflicts=shutdown.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/hipexo-clock-restore
ExecStop=/usr/local/sbin/hipexo-clock-save

[Install]
WantedBy=sysinit.target
EOF

cat > /etc/systemd/system/hipexo-clock-save.service <<'EOF'
[Unit]
Description=Save the current time for the next boot

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/hipexo-clock-save
EOF

cat > /etc/systemd/system/hipexo-clock-save.timer <<'EOF'
[Unit]
Description=Save the time every 5 minutes (the Jetson is usually unplugged, not shut down)

[Timer]
OnBootSec=1min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
EOF

echo 'uncertainty_aware ALL=(root) NOPASSWD: /usr/local/sbin/hipexo-clock-set' > /etc/sudoers.d/hipexo-clock.tmp
chmod 440 /etc/sudoers.d/hipexo-clock.tmp
visudo -cf /etc/sudoers.d/hipexo-clock.tmp
mv /etc/sudoers.d/hipexo-clock.tmp /etc/sudoers.d/hipexo-clock

systemctl daemon-reload
systemctl enable hipexo-clock.service hipexo-clock-save.timer
systemctl start hipexo-clock.service hipexo-clock-save.timer
echo "hipexo clock setup done"
