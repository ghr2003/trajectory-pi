import { Type } from 'typebox';

export function jsonDocument(description) {
  return Type.Union([
    Type.Record(Type.String(), Type.Unknown()),
    Type.Array(Type.Unknown()),
    Type.String({minLength:2,maxLength:1024*1024}),
  ], {description});
}

export function parsedDocument(value) {
  const document = typeof value === 'string' ? JSON.parse(value) : structuredClone(value);
  if (!document || typeof document !== 'object') {
    throw new Error('The submitted JSON must be an object or array.');
  }
  return document;
}
