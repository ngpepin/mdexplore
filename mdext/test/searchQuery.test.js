'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');

const {
  SEARCH_CLOSE_WORD_GAP,
  tokenizeMatchQuery,
  extractSearchTerms,
  extractNearTermGroups,
} = require('../src/searchQuery');

test('tokenizer preserves quote semantics and normalizes CLOSE to NEAR', () => {
  assert.deepEqual(
    tokenizeMatchQuery(String.raw`alpha 'Beta Gamma' "Delta Epsilon" CLOSE(one,two)`),
    [
      ['TERM', 'alpha', false],
      ['TERM', 'Beta Gamma', true],
      ['TERM', 'Delta Epsilon', false],
      ['NEAR', 'NEAR', false],
      ['LPAREN', '(', false],
      ['TERM', 'one', false],
      ['COMMA', ',', false],
      ['TERM', 'two', false],
      ['RPAREN', ')', false],
    ],
  );
});

test('extractSearchTerms preserves trailing-space intent and de-duplicates by case mode', () => {
  assert.deepEqual(
    extractSearchTerms(`'The ' the the "The "`),
    [
      ['The ', true],
      ['The ', false],
      ['the', false],
    ],
  );
});

test('extractNearTermGroups preserves case mode and quoted spacing', () => {
  assert.deepEqual(
    extractNearTermGroups(`NEAR('The ' "quick brown" hazmat)`),
    [[['The ', true], ['quick brown', false], ['hazmat', false]]],
  );
});

test('exports the mdexplore NEAR word-gap constant', () => {
  assert.equal(SEARCH_CLOSE_WORD_GAP, 50);
});