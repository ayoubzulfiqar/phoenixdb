/// Supervised request/response worker isolates, shared by the async clients.
///
/// One long-lived isolate owns a native handle and serves requests in order.
/// The supervision is what the async APIs rely on:
///
/// * a failed open is reported, never a hang (the isolate's exit reaches the
///   boot port too);
/// * if the worker dies later — a native abort, an uncaught error — every
///   in-flight and later call fails with a [PhoenixException] instead of
///   waiting forever;
/// * the final request (close) stops the worker even when it throws, so the
///   isolate can never outlive its client.
library;

import 'dart:async';
import 'dart:isolate';

import 'phoenixdb_base.dart';

/// Sent by a worker that could not open its resource.
class WorkerBootFailure {
  /// What went wrong.
  final String message;

  /// Native status code, or -1.
  final int status;

  /// Creates a boot failure.
  const WorkerBootFailure(this.message, this.status);
}

/// One request on the wire.
class _Call {
  final int id;
  final Object? request;
  final SendPort reply;

  const _Call(this.id, this.request, this.reply);
}

/// One response on the wire.
class _Reply {
  final int id;
  final Object? result;
  final String? error;
  final int? status;

  const _Reply(this.id, {this.result, this.error, this.status});
}

/// Worker side: opens the resource with [open], then answers every request
/// with [handle] until a request for which [isFinal] is true has been served.
void serveWorker<T>(
  SendPort ready,
  T Function() open,
  Object? Function(T resource, Object? request) handle,
  bool Function(Object? request) isFinal,
) {
  final commands = ReceivePort();
  final T resource;
  try {
    resource = open();
  } on PhoenixException catch (e) {
    ready.send(WorkerBootFailure(e.message, e.status));
    commands.close();
    return;
  } catch (e) {
    ready.send(WorkerBootFailure(e.toString(), -1));
    commands.close();
    return;
  }
  ready.send(commands.sendPort);

  commands.listen((message) {
    if (message is! _Call) return;
    try {
      message.reply.send(
        _Reply(message.id, result: handle(resource, message.request)),
      );
    } on PhoenixException catch (e) {
      message.reply.send(
        _Reply(message.id, error: e.message, status: e.status),
      );
    } catch (e) {
      message.reply.send(_Reply(message.id, error: e.toString()));
    } finally {
      // Even when the final request fails the resource is gone, so stop
      // listening: otherwise the isolate outlives the client forever.
      if (isFinal(message.request)) commands.close();
    }
  });
}

/// Client side of a supervised worker.
class WorkerClient {
  final SendPort _commands;
  final ReceivePort _responses;
  final ReceivePort _errors;
  final Map<int, Completer<Object?>> _pending = {};
  final String _what;
  int _nextId = 1;
  bool _closed = false;
  Future<void>? _closing;
  PhoenixException? _dead;

  WorkerClient._(this._commands, this._responses, this._errors, this._what) {
    _errors.listen((message) {
      final detail = message is List && message.isNotEmpty
          ? message.first
          : message;
      _fail(PhoenixException(-1, '$_what worker crashed: $detail'));
    });
  }

  void _receive(Object? message) {
    if (message == null) {
      _fail(PhoenixException(-1, '$_what worker isolate exited'));
      return;
    }
    if (message is! _Reply) return;
    final completer = _pending.remove(message.id);
    if (completer == null) return;
    if (message.error != null) {
      completer.completeError(
        PhoenixException(message.status ?? -1, message.error!),
      );
    } else {
      completer.complete(message.result);
    }
  }

  /// Spawns [entry] with the boot message built by [boot] (which receives
  /// the port the worker must report readiness on) and waits for it to open.
  static Future<WorkerClient> spawn<B>(
    void Function(B boot) entry,
    B Function(SendPort ready) boot, {
    required String debugName,
    required String what,
  }) async {
    final ready = ReceivePort();
    final responses = ReceivePort();
    final errors = ReceivePort();
    final exitedDuringOpen = Completer<Object?>();
    void Function(Object?) receive = (message) {
      if (message == null && !exitedDuringOpen.isCompleted) {
        exitedDuringOpen.complete(null);
      }
    };
    responses.listen((message) => receive(message));
    try {
      await Isolate.spawn(
        entry,
        boot(ready.sendPort),
        debugName: debugName,
        onExit: responses.sendPort,
        onError: errors.sendPort,
      );
    } catch (_) {
      ready.close();
      responses.close();
      errors.close();
      rethrow;
    }
    final first = await Future.any([ready.first, exitedDuringOpen.future]);
    ready.close();
    if (first is! SendPort || exitedDuringOpen.isCompleted) {
      responses.close();
      errors.close();
      final failure = first is WorkerBootFailure
          ? first
          : const WorkerBootFailure('worker exited during open', -1);
      throw PhoenixException(
        failure.status,
        'failed to open $what: ${failure.message}',
      );
    }
    final client = WorkerClient._(first, responses, errors, what);
    receive = client._receive;
    return client;
  }

  /// Whether the client was closed or the worker died.
  bool get isClosed => _closed || _dead != null || _closing != null;

  /// Sends [request] and completes with the worker's result.
  Future<Object?> call(Object? request) {
    final dead = _dead;
    if (dead != null) return Future.error(dead);
    if (isClosed) {
      return Future.error(PhoenixException(-2, '$_what is closed'));
    }
    return _send(request);
  }

  Future<Object?> _send(Object? request) {
    final id = _nextId++;
    final completer = Completer<Object?>();
    _pending[id] = completer;
    try {
      _commands.send(_Call(id, request, _responses.sendPort));
    } catch (error, stack) {
      _pending.remove(id);
      completer.completeError(error, stack);
    }
    return completer.future;
  }

  /// Sends the final [request] and releases the client. Idempotent.
  Future<void> close(Object? request) => _closing ??= _close(request);

  Future<void> _close(Object? request) async {
    if (_closed) return;
    if (_dead != null) {
      _closed = true;
      return;
    }
    try {
      await _send(request);
    } finally {
      _closed = true;
      final error = PhoenixException(
        -1,
        '$_what closed while a call was in flight',
      );
      for (final completer in _pending.values) {
        if (!completer.isCompleted) completer.completeError(error);
      }
      _pending.clear();
      _shutdownPorts();
    }
  }

  void _fail(PhoenixException error) {
    _dead ??= error;
    for (final completer in _pending.values) {
      if (!completer.isCompleted) completer.completeError(error);
    }
    _pending.clear();
    _shutdownPorts();
  }

  void _shutdownPorts() {
    _responses.close();
    _errors.close();
  }
}
