/// Streams change notifications from a dedicated isolate.
///
/// `phoenix_watch_poll` blocks, so it cannot share an isolate with anything
/// else — including the request/response worker the async clients use for
/// their normal calls. Each subscription therefore gets its own isolate, which
/// opens its own handle on the same path. Handles opened in one process share
/// the engine, so that watcher sees the very writes the other isolate makes.
///
/// The poll timeout is short and the loop yields between polls, so a cancel
/// message is processed promptly instead of waiting out a long block.
library;

import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'collection.dart';
import 'phoenixdb_base.dart';
import 'watch.dart';

/// How long one native poll blocks before the loop checks for a cancel.
const _pollTimeout = Duration(milliseconds: 200);

/// What to subscribe to.
class WatchSpec {
  /// Database file, or collection directory when [collection] is set.
  final String path;

  /// Overrides native library discovery.
  final String? libraryPath;

  /// Key prefix; ignored for a collection (which always reports ids).
  final Uint8List? prefix;

  /// Changes buffered before the oldest are dropped.
  final int capacity;

  /// Deliver written values as well as keys.
  final bool values;

  /// Watch a collection's documents rather than raw keys.
  final bool collection;

  /// Creates a specification.
  const WatchSpec({
    required this.path,
    this.libraryPath,
    this.prefix,
    this.capacity = 1024,
    this.values = false,
    this.collection = false,
  });
}

/// Sent by the watcher isolate once it is subscribed.
class _Ready {
  final SendPort control;
  const _Ready(this.control);
}

/// Sent when the isolate could not subscribe, or died trying.
class _Failed {
  final String message;
  final int status;
  const _Failed(this.message, this.status);
}

enum _Control { acknowledge, stop }

class _Batch {
  final List<Change> changes;
  final int dropped;
  const _Batch(this.changes, this.dropped);
}

class _Boot {
  final SendPort events;
  final WatchSpec spec;
  const _Boot(this.events, this.spec);
}

void _watchMain(_Boot boot) async {
  final control = ReceivePort();
  Object? resource;
  ChangeWatcher? watcher;
  var stop = false;
  Completer<void>? acknowledge;
  control.listen((message) {
    if (message == _Control.stop) stop = true;
    final pending = acknowledge;
    if (pending != null && !pending.isCompleted) pending.complete();
  });
  try {
    if (boot.spec.collection) {
      final collection = PhoenixCollection.open(
        boot.spec.path,
        libraryPath: boot.spec.libraryPath,
      );
      resource = collection;
      watcher = collection.rawWatcher(capacity: boot.spec.capacity);
    } else {
      final db = PhoenixDatabase.open(
        boot.spec.path,
        libraryPath: boot.spec.libraryPath,
      );
      resource = db;
      watcher = db.watch(
        prefix: boot.spec.prefix,
        capacity: boot.spec.capacity,
        values: boot.spec.values,
      );
    }
    boot.events.send(_Ready(control.sendPort));
    while (!stop) {
      final previous = watcher.dropped;
      final changes = watcher.poll(timeout: _pollTimeout);
      final dropped = watcher.dropped - previous;
      if (changes.isNotEmpty || dropped > 0) {
        final delivery = acknowledge = Completer<void>();
        boot.events.send(_Batch(changes, dropped));
        await delivery.future;
        acknowledge = null;
      }
      if (watcher.isFinished) break;
      // Allow the control port to run between blocking polls.
      await Future<void>.delayed(Duration.zero);
    }
  } on PhoenixException catch (e) {
    boot.events.send(_Failed(e.message, e.status));
  } catch (e) {
    boot.events.send(_Failed('$e', -1));
  } finally {
    try {
      watcher?.close();
      switch (resource) {
        case PhoenixCollection collection:
          collection.close();
        case PhoenixDatabase db:
          db.close();
      }
    } finally {
      control.close();
    }
  }
}

/// A running subscription with one unacknowledged batch across isolates.
class WatchSession {
  final ReceivePort _events = ReceivePort();
  final Completer<void> _exited = Completer();
  final Completer<void> _ready = Completer();
  SendPort? _control;
  bool _stopped = false;

  WatchSession._();

  /// Completes when the subscription is registered or startup has failed.
  Future<void> get ready => _ready.future;

  /// Stops the native subscription and waits for its isolate to exit.
  Future<void> stop() {
    _stopped = true;
    _control?.send(_Control.stop);
    return _exited.future;
  }

  /// Creates a lazy stream and lets its owner track the subscription lifetime.
  static Stream<T> stream<T>(
    WatchSpec spec,
    T Function(Change) project, {
    required bool Function(WatchSession) register,
    required void Function(WatchSession) unregister,
  }) {
    late StreamController<T> controller;
    WatchSession? session;
    var pendingAck = false;
    var lastTs = 0;
    void acknowledge() {
      if (pendingAck && !controller.isPaused) {
        pendingAck = false;
        session?._control?.send(_Control.acknowledge);
      }
    }

    controller = StreamController<T>(
      sync: true,
      onListen: () {
        final active = WatchSession._();
        if (!register(active)) {
          scheduleMicrotask(() {
            controller.addError(
              const PhoenixException(-2, 'watch owner is closed'),
            );
            controller.close();
          });
          active._events.close();
          return;
        }
        session = active;
        active._start(
          spec,
          onBatch: (batch) {
            pendingAck = true;
            if (batch.dropped > 0) {
              controller.add(
                project(
                  Change(
                    kind: ChangeKind.reset,
                    key: Uint8List(0),
                    commitTs: batch.changes.isEmpty
                        ? lastTs
                        : batch.changes.first.commitTs,
                    dropped: batch.dropped,
                  ),
                ),
              );
            }
            for (final change in batch.changes) {
              if (active._stopped) break;
              lastTs = change.commitTs;
              controller.add(project(change));
            }
            acknowledge();
          },
          onError: controller.addError,
          onExit: () {
            unregister(active);
            controller.close();
          },
        );
      },
      onResume: acknowledge,
      onCancel: () => session?.stop(),
    );
    return controller.stream;
  }

  Future<void> _start(
    WatchSpec spec, {
    required void Function(_Batch) onBatch,
    required void Function(Object) onError,
    required void Function() onExit,
  }) async {
    void finish() {
      _stopped = true;
      _events.close();
      if (!_ready.isCompleted) _ready.complete();
      if (!_exited.isCompleted) {
        _exited.complete();
        onExit();
      }
    }

    _events.listen((message) {
      switch (message) {
        case _Ready(control: final port):
          _control = port;
          _ready.complete();
          if (_stopped) port.send(_Control.stop);
        case _Batch batch:
          if (!_stopped) onBatch(batch);
        case _Failed(message: final detail, status: final status):
          if (!_stopped) onError(PhoenixException(status, detail));
        case List<Object?> error:
          if (!_stopped) {
            onError(
              PhoenixException(
                -1,
                'watch isolate failed: ${error.firstOrNull}',
              ),
            );
          }
        case null:
          finish();
      }
    });
    try {
      await Isolate.spawn(
        _watchMain,
        _Boot(_events.sendPort, spec),
        debugName: 'phoenixdb-watch',
        onExit: _events.sendPort,
        onError: _events.sendPort,
      );
    } catch (e) {
      if (!_stopped) onError(PhoenixException(-1, 'watch isolate failed: $e'));
      finish();
    }
  }
}
