"""The Jetson as a Bluetooth LE peripheral (BlueZ over D-Bus): one service with a notify characteristic (status out)
and a write characteristic (commands in), advertised as ``ble_protocol.DEVICE_NAME``.

    peripheral = start_peripheral(on_write)     # GLib main loop in a daemon thread; on_write(bytes) runs there
    peripheral.publish(packet)                  # from any thread: notify subscribers (dropped while none are)

Needs the system's bluetoothd and permission to register GATT applications on D-Bus (root or the ``bluetooth``
group). Classes here are D-Bus objects: BlueZ calls their methods, so they own the object path and properties.
"""
from dataclasses import dataclass
import logging
import threading
from typing import Callable

import dbus
import dbus.mainloop.glib
import dbus.service
from gi.repository import GLib

import ble_protocol as bp

log = logging.getLogger(__name__)

BLUEZ = 'org.bluez'
ADAPTER_PATH = '/org/bluez/hci0'
GATT_MANAGER = 'org.bluez.GattManager1'
AD_MANAGER = 'org.bluez.LEAdvertisingManager1'
DBUS_PROPERTIES = 'org.freedesktop.DBus.Properties'
DBUS_OM = 'org.freedesktop.DBus.ObjectManager'
APP_PATH = '/org/hipexo'
TIMEOUT_S = 10.0                                         # D-Bus registration calls
ADVERT_REFRESH_S = 10                                    # re-advertise period while no client is subscribed


class InvalidArgs(dbus.exceptions.DBusException):
    _dbus_error_name = 'org.freedesktop.DBus.Error.InvalidArgs'


class Characteristic(dbus.service.Object):
    """A GATT characteristic: ``notify`` streams values to subscribers, ``write`` hands written bytes to a callback."""

    def __init__(self, bus: dbus.SystemBus, path: str, uuid: str, flags: list[str], service_path: str,
                 on_write: Callable[[bytes], None] | None = None) -> None:
        self.path, self.uuid, self.flags, self.service_path, self.on_write = path, uuid, flags, service_path, on_write
        self.notifying = False
        self.value = dbus.Array([], signature = 'y')
        super().__init__(bus, path)

    def get_properties(self) -> dict:
        return {'org.bluez.GattCharacteristic1': {'Service': dbus.ObjectPath(self.service_path), 'UUID': self.uuid,
                                                  'Flags': self.flags}}

    @dbus.service.method(DBUS_PROPERTIES, in_signature = 's', out_signature = 'a{sv}')
    def GetAll(self, interface: str) -> dict:
        if interface != 'org.bluez.GattCharacteristic1':
            raise InvalidArgs()
        return self.get_properties()[interface]

    @dbus.service.method('org.bluez.GattCharacteristic1', in_signature = 'a{sv}', out_signature = 'ay')
    def ReadValue(self, options: dict) -> dbus.Array:
        return self.value

    @dbus.service.method('org.bluez.GattCharacteristic1', in_signature = 'aya{sv}')
    def WriteValue(self, value: dbus.Array, options: dict) -> None:
        if self.on_write is not None:
            self.on_write(bytes(value))

    @dbus.service.method('org.bluez.GattCharacteristic1')
    def StartNotify(self) -> None:
        self.notifying = True
        log.info('BLE: client subscribed')

    @dbus.service.method('org.bluez.GattCharacteristic1')
    def StopNotify(self) -> None:
        self.notifying = False
        log.info('BLE: client unsubscribed')

    @dbus.service.signal(DBUS_PROPERTIES, signature = 'sa{sv}as')
    def PropertiesChanged(self, interface: str, changed: dict, invalidated: list) -> None:
        pass

    def notify(self, data: bytes) -> bool:
        """Main-loop thread only (via GLib.idle_add). Returns False so idle_add runs it once."""
        self.value = dbus.Array(data, signature = 'y')
        if self.notifying:
            self.PropertiesChanged('org.bluez.GattCharacteristic1', {'Value': self.value}, [])
        return False


class Service(dbus.service.Object):
    def __init__(self, bus: dbus.SystemBus, path: str, uuid: str) -> None:
        self.path, self.uuid, self.characteristics = path, uuid, []
        super().__init__(bus, path)

    def get_properties(self) -> dict:
        return {'org.bluez.GattService1': {'UUID': self.uuid, 'Primary': True,
                                           'Characteristics': dbus.Array([dbus.ObjectPath(c.path) for c in self.characteristics],
                                                                         signature = 'o')}}


class Application(dbus.service.Object):
    """The object tree BlueZ walks (ObjectManager) to find the service and its characteristics."""

    def __init__(self, bus: dbus.SystemBus, service: Service) -> None:
        self.service = service
        super().__init__(bus, APP_PATH)

    @dbus.service.method(DBUS_OM, out_signature = 'a{oa{sa{sv}}}')
    def GetManagedObjects(self) -> dict:
        objects = {dbus.ObjectPath(self.service.path): self.service.get_properties()}
        objects.update({dbus.ObjectPath(c.path): c.get_properties() for c in self.service.characteristics})
        return objects


class Advertisement(dbus.service.Object):
    def __init__(self, bus: dbus.SystemBus, path: str) -> None:
        self.path = path
        super().__init__(bus, path)

    @dbus.service.method(DBUS_PROPERTIES, in_signature = 's', out_signature = 'a{sv}')
    def GetAll(self, interface: str) -> dict:
        if interface != 'org.bluez.LEAdvertisement1':
            raise InvalidArgs()
        # name only: flags (3) + 128-bit service UUID (18) + name (16) overflow the 31-byte advert and BlueZ 5.64 then
        # drops the name; the service is still found after connecting
        return {'Type': 'peripheral', 'LocalName': dbus.String(bp.DEVICE_NAME)}

    @dbus.service.method('org.bluez.LEAdvertisement1')
    def Release(self) -> None:
        log.info('BLE: advertisement released')


@dataclass
class Peripheral:
    status: Characteristic
    loop: GLib.MainLoop

    def publish(self, data: bytes) -> None:
        """Thread-safe: queue one notification on the main loop."""
        GLib.idle_add(self.status.notify, data)


def start_peripheral(on_write: Callable[[bytes], None]) -> Peripheral:
    """Register the service and advertisement on hci0 and run the GLib loop in a daemon thread. Raises if BlueZ
    refuses (adapter missing or powered off, or no D-Bus permission)."""
    dbus.mainloop.glib.DBusGMainLoop(set_as_default = True)
    bus = dbus.SystemBus()
    adapter = bus.get_object(BLUEZ, ADAPTER_PATH)
    props = dbus.Interface(adapter, DBUS_PROPERTIES)
    props.Set('org.bluez.Adapter1', 'Powered', dbus.Boolean(True), timeout = TIMEOUT_S)
    props.Set('org.bluez.Adapter1', 'Alias', dbus.String(bp.DEVICE_NAME), timeout = TIMEOUT_S)   # name when connected

    service = Service(bus, f'{APP_PATH}/service0', bp.SERVICE_UUID)
    status = Characteristic(bus, f'{service.path}/char0', bp.STATUS_UUID, ['read', 'notify'], service.path)
    command = Characteristic(bus, f'{service.path}/char1', bp.COMMAND_UUID, ['write', 'write-without-response'],
                             service.path, on_write)
    service.characteristics = [status, command]
    app = Application(bus, service)
    advert = Advertisement(bus, f'{APP_PATH}/advert0')

    loop = GLib.MainLoop()
    errors: list[str] = []
    registered = threading.Event()

    def on_error(what: str) -> Callable:
        def handler(error: dbus.exceptions.DBusException) -> None:
            errors.append(f'{what}: {error}')
            registered.set()
        return handler

    pending = {'count': 2}

    def on_ok() -> None:
        pending['count'] -= 1
        if pending['count'] == 0:
            registered.set()

    dbus.Interface(adapter, GATT_MANAGER).RegisterApplication(app, {},
                                                              reply_handler = on_ok, error_handler = on_error('GATT'))
    dbus.Interface(adapter, AD_MANAGER).RegisterAdvertisement(advert.path, {}, reply_handler = on_ok,
                                                              error_handler = on_error('advertisement'))
    ad_manager = dbus.Interface(adapter, AD_MANAGER)

    def refresh_advert() -> bool:
        """While no client is subscribed, re-register the advertisement: the Jetson's Realtek radio stops advertising
        after a connection the kernel never hears about ('ACL packet for unknown connection handle'), while BlueZ still
        counts the advertisement as active."""
        if not status.notifying:
            ad_manager.UnregisterAdvertisement(advert.path, reply_handler = lambda: ad_manager.RegisterAdvertisement(
                advert.path, {}, reply_handler = lambda: None,
                error_handler = lambda e: log.warning('BLE: re-advertise failed: %s', e)),
                error_handler = lambda e: log.warning('BLE: unregister advert failed: %s', e))
        return True                                                                 # keep the timer

    GLib.timeout_add_seconds(ADVERT_REFRESH_S, refresh_advert)
    threading.Thread(target = loop.run, name = 'ble', daemon = True).start()
    if not registered.wait(TIMEOUT_S) or errors:
        loop.quit()
        raise RuntimeError(f'BLE registration failed: {errors or "timed out"}')
    log.info('BLE: advertising as %s', bp.DEVICE_NAME)
    return Peripheral(status, loop)
