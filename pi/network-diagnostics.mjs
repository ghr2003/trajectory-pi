// Record transport failure metadata only; never credentials, headers, or request bodies.
const originalFetch = globalThis.fetch;
globalThis.fetch = async function (input, init) {
  try {
    return await originalFetch(input, init);
  } catch (error) {
    const causes = [];
    for (let e = error, n = 0; e && n < 4; e = e.cause, n++) {
      causes.push({ name: e.name, code: e.code, message: e.message });
    }
    process.stderr.write(
      `[network_failure] ${JSON.stringify({
        time: new Date().toISOString(),
        method: init?.method,
        body_bytes: typeof init?.body === 'string' ? Buffer.byteLength(init.body) : init?.body?.byteLength,
        causes,
      })}\n`
    );
    throw error;
  }
};
