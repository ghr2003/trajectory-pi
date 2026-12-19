import { readFile } from 'node:fs/promises';
import { InMemoryCredentialStore } from '@earendil-works/pi-ai';

// Optional credential-format adapter only. Pi owns provider requests and OAuth.
// Do not copy credentials into a run, or rotate another application's refresh token.
export async function codexSubscriptionCredentials(path) {
  const source = JSON.parse(await readFile(path, 'utf8'));
  const access = source.tokens?.access_token;
  if (source.auth_mode !== 'chatgpt' || !access) {
    throw new Error('Configured Codex authentication is not a ChatGPT subscription.');
  }
  const payload = JSON.parse(Buffer.from(access.split('.')[1], 'base64url').toString('utf8'));
  const expires = payload.exp * 1000;
  if (!(expires > Date.now() + 300000)) {
    throw new Error('Codex subscription token needs renewal; sign in using Pi /login or renew Codex.');
  }
  const credentials = new InMemoryCredentialStore();
  await credentials.modify('openai-codex', async () => ({
    type: 'oauth',
    access,
    refresh: '',
    expires,
    accountId: source.tokens.account_id ?? payload['https://api.openai.com/auth']?.chatgpt_account_id,
  }));
  return credentials;
}
