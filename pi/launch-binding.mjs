import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';

export async function launchBinding(values) {
  const configPath = resolve(values.config);
  const bytes = await readFile(configPath);
  const config = JSON.parse(bytes);
  if (!values['launch-receipt'] || !values['prompt-file'] || values.prompt) {
    throw new Error('Guardian launch receipt required');
  }
  const receipt = JSON.parse(await readFile(resolve(values['launch-receipt'])));
  const promptPath = resolve(values['prompt-file']);
  const prompt = await readFile(promptPath);
  const sha = x => createHash('sha256').update(x).digest('hex');
  if (
    receipt.schema !== 'trajectory.controller_launch.v1' ||
    receipt.owner_pid !== process.ppid ||
    receipt.session_path !== configPath ||
    receipt.prompt_path !== promptPath ||
    receipt.session_sha256 !== sha(bytes) ||
    receipt.prompt_sha256 !== sha(prompt) ||
    receipt.run_id !== config.run_id ||
    receipt.release_id !== config.release.release_id ||
    receipt.resume !== Boolean(values.resume)
  ) {
    throw new Error('Guardian ownership/configuration mismatch');
  }
  return { config, configPath, prompt: prompt.toString('utf8') };
}
