/// Semantic response caching: reuse an answer when a new prompt means the
/// same thing as one already answered.
library;

import 'dart:convert';

import '../collection.dart';
import 'chat.dart';
import 'embedder.dart';

/// Caches model responses by prompt similarity.
///
/// Prompts are embedded and stored with their responses in a
/// [DocumentStore]; a lookup returns the response of the most similar prior
/// prompt when its similarity reaches [threshold]. Use a cosine-metric
/// collection (the default), so similarity is a cosine in `[-1, 1]`.
///
/// Entries are scoped by [namespace] — use one per model and system prompt,
/// since a cached answer is only valid for the setup that produced it — and
/// expire after [ttl].
class SemanticCache {
  /// Where entries live (may be shared with other data; entries are tagged).
  final DocumentStore store;

  /// Embeds prompts.
  final Embedder embedder;

  /// Minimum cosine similarity for a hit.
  final double threshold;

  /// Entry lifetime, or `null` for no expiry.
  final Duration? ttl;

  /// Scope of the entries.
  final String namespace;

  /// Lookups answered from the cache.
  int hits = 0;

  /// Lookups that missed.
  int misses = 0;

  /// Creates a cache.
  SemanticCache({
    required this.store,
    required this.embedder,
    this.namespace = 'default',
    this.threshold = 0.95,
    this.ttl,
  }) {
    if (store.dimensions != embedder.dimensions) {
      throw ArgumentError(
        'the store holds ${store.dimensions}-dimensional vectors but the '
        'embedder produces ${embedder.dimensions}',
      );
    }
  }

  Filter _scope(String? identity) => Filter.and([
    Filter.eq('kind', 'semantic-cache'),
    Filter.eq('namespace', namespace),
    if (identity == null)
      Filter.exists('request_scope', false)
    else
      Filter.eq('request_scope', _id('', identity)),
    if (ttl != null)
      Filter.gte(
        'created_at',
        DateTime.now().millisecondsSinceEpoch - ttl!.inMilliseconds,
      ),
  ]);

  static String _id(String namespace, String prompt) {
    // Two independent 32-bit FNV-1a hashes: ids must stay under 128 bytes.
    var a = 0x811c9dc5, b = 0x050c5d1f;
    for (final x in utf8.encode('$namespace\u0000$prompt')) {
      a = ((a ^ x) * 0x01000193) & 0xffffffff;
      b = ((b ^ x) * 0x01000193 + 0x9e37) & 0xffffffff;
    }
    return 'cache:${a.toRadixString(16).padLeft(8, '0')}'
        '${b.toRadixString(16).padLeft(8, '0')}';
  }

  /// The cached response for a prompt similar to [prompt], or `null`.
  Future<String?> lookup(String prompt) => _lookup(prompt, null);

  Future<String?> _lookup(String prompt, String? identity) async {
    // `document`, matching [put]: this compares a prompt with stored prompts,
    // not a query with documents. An asymmetric embedder (Voyage and friends)
    // gives a text different vectors per purpose, so mixing them here would
    // put self-similarity below any sensible threshold and never hit.
    final vector = await embedder.embedOne(prompt);
    final found = await store.query(
      CollectionQuery(
        vector: vector,
        filter: _scope(identity),
        k: 1,
        includeText: false,
      ),
    );
    final best = found.isEmpty ? null : found.first;
    final similarity = best?.vectorScore;
    // Negated deliberately: a NaN similarity (a zero-norm embedding gives
    // one) must count as a miss, and `similarity < threshold` would not.
    if (best == null || similarity == null || !(similarity >= threshold)) {
      misses++;
      return null;
    }
    final response = best.metadata?['response'];
    if (response is! String ||
        response.isEmpty ||
        best.metadata?['request_identity'] != identity) {
      misses++;
      return null;
    }
    hits++;
    return response;
  }

  /// Stores [response] as the answer to [prompt].
  ///
  /// An empty response is not stored: it would be served forever as a hit.
  Future<void> put(String prompt, String response) =>
      _put(prompt, response, null);

  Future<void> _put(String prompt, String response, String? identity) async {
    if (response.isEmpty) return;
    final vector = await embedder.embedOne(prompt);
    await store.upsert([
      Document(
        _id(
          namespace,
          identity == null ? prompt : jsonEncode([identity, prompt]),
        ),
        metadata: {
          'kind': 'semantic-cache',
          'namespace': namespace,
          'prompt': prompt,
          'response': response,
          if (identity != null) 'request_scope': _id('', identity),
          'request_identity': ?identity,
          'created_at': DateTime.now().millisecondsSinceEpoch,
        },
        vector: vector,
      ),
    ]);
  }

  /// Removes every entry in this namespace; returns how many.
  Future<int> clear() async {
    final entries = await store.list(
      filter:
          Filter.eq('kind', 'semantic-cache') &
          Filter.eq('namespace', namespace),
    );
    if (entries.isEmpty) return 0;
    return store.delete([for (final e in entries) e.id]);
  }

  /// [model] answering from this cache when it can.
  ChatModel wrap(ChatModel model) => CachedChatModel(model, this);
}

/// A [ChatModel] that consults a [SemanticCache] before calling the model.
///
/// The cache key is the whole rendered conversation, so only a conversation
/// that says the same thing hits — typically a first question.
class CachedChatModel implements ChatModel {
  /// The model called on a miss.
  final ChatModel inner;

  /// The cache.
  final SemanticCache cache;

  /// Wraps [inner].
  CachedChatModel(this.inner, this.cache);

  @override
  String get model => inner.model;

  (String, String)? _key(
    List<ChatMessage> messages,
    String? system,
    int? maxTokens,
  ) {
    if (messages.any(
      (m) => m.toolCalls.isNotEmpty || m.toolResults.isNotEmpty,
    )) {
      return null;
    }
    final (sys, rest) = splitSystem(messages, system);
    final prompt = jsonEncode([
      for (final message in rest) [message.role.name, message.content],
    ]);
    final identity = jsonEncode([
      inner.runtimeType.toString(),
      inner.model,
      sys,
      maxTokens,
    ]);
    return (prompt, identity);
  }

  @override
  Future<ChatResponse> complete(
    List<ChatMessage> messages, {
    String? system,
    int? maxTokens,
  }) async {
    final key = _key(messages, system, maxTokens);
    final cached = key == null ? null : await cache._lookup(key.$1, key.$2);
    if (cached != null) {
      return ChatResponse(cached, stopReason: 'cache_hit', model: inner.model);
    }
    final response = await inner.complete(
      messages,
      system: system,
      maxTokens: maxTokens,
    );
    // Truncated answers are not worth replaying.
    if (!response.truncated && key != null) {
      await cache._put(key.$1, response.text, key.$2);
    }
    return response;
  }

  @override
  Stream<String> stream(
    List<ChatMessage> messages, {
    String? system,
    int? maxTokens,
  }) async* {
    final key = _key(messages, system, maxTokens);
    final cached = key == null ? null : await cache._lookup(key.$1, key.$2);
    if (cached != null) {
      yield cached;
      return;
    }
    final text = StringBuffer();
    var complete = false;
    try {
      await for (final delta in inner.stream(
        messages,
        system: system,
        maxTokens: maxTokens,
      )) {
        text.write(delta);
        yield delta;
      }
      complete = true;
    } finally {
      // Only a stream that ran to completion is worth replaying: a truncated
      // or failed one would be served to every similar prompt from now on.
      if (complete && key != null) {
        await cache._put(key.$1, text.toString(), key.$2);
      }
    }
  }

  @override
  void close() => inner.close();
}
