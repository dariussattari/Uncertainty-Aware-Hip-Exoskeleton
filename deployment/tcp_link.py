"""The live runtime's GUI link over TCP: the USB-C cable's network (the Jetson is 192.168.55.1) instead of Bluetooth.

Same bytes as the Bluetooth link (``ble_protocol``): status packets out, command packets in. One GUI at a time; a new
connection replaces the old one. ``publish`` never blocks the control loop: if the GUI cannot keep up, packets drop.
"""
from collections.abc import Callable
import logging
import socket
import threading

log = logging.getLogger(__name__)

class TcpLink:
    """Listening socket plus the current client (owned state: the connection's lifecycle)."""

    def __init__(self, host: str, port: int, on_write: Callable[[bytes], None]) -> None:
        self.on_write = on_write
        self.client: socket.socket | None = None
        self.lock = threading.Lock()
        self.server = socket.create_server((host, port), reuse_port = True)
        threading.Thread(target = self.serve, name = 'tcp', daemon = True).start()
        log.info('TCP: GUI link on %s:%d', host, port)

    def serve(self) -> None:
        """Accept clients; each gets a reader thread, and the newest one gets the status stream."""
        while True:                                                                 # server: runs for the process
            conn, address = self.server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(None)
            with self.lock:
                if self.client is not None:
                    self.client.close()
                self.client = conn
            log.info('TCP: GUI connected from %s', address[0])
            threading.Thread(target = self.read, args = (conn,), name = 'tcp-read', daemon = True).start()

    def read(self, conn: socket.socket) -> None:
        try:
            for data in iter(lambda: conn.recv(256), b''):
                self.on_write(data)
        except OSError as error:
            log.info('TCP: read ended (%s)', error)
        with self.lock:
            if self.client is conn:
                self.client = None
        conn.close()
        log.info('TCP: GUI disconnected')

    def publish(self, data: bytes) -> None:
        with self.lock:
            conn = self.client
        if conn is not None:
            try:
                conn.send(data, socket.MSG_DONTWAIT)       # never blocks the tick; a partial packet is resynced by
            except OSError:                                # the GUI's StatusParser (start / end bytes)
                pass                                       # buffer full or link gone: drop; the reader closes it
