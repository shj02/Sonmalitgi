// 학습 기록 저장 (단어장·성취도에서 씀)
// 이 브라우저(localStorage)에 항상 저장하고, 로그인하면 계정(Firebase, js/account.js)에도 같이 저장함
// 저장 모양: { uid: 로그인한 계정(없으면 null), words: { 단어: { tries, correct, almost, wrong, last(시각), lastResult } } }
// 단어 이름은 모델 단어 그대로 (화면 이름 아님: 감사합니다, 형 ...)
const Progress = (() => {
  const KEY = 'sonmalitgi.progress.v1';
  let data = { uid: null, words: {} };
  let sync = null;                                          // 로그인하면 { saveWord(단어, 기록), saveAll(전체) }
  const listeners = [];

  function load() {
    try {
      const d = JSON.parse(localStorage.getItem(KEY));
      if (d && typeof d.words === 'object') data = { uid: d.uid || null, words: d.words };
    } catch {}                                              // 저장소를 못 쓰는 브라우저(사생활 보호 창 등)는 기록 없이 동작
  }
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(data)); } catch {}
  }
  const changed = () => listeners.forEach(fn => fn());
  const report = p => { if (p && p.catch) p.catch(e => console.warn('기록을 계정에 저장하지 못했어요', e)); };
  load();

  return {
    // result: 'correct'(1등) | 'almost'(2~3등, 40% 이상) | 'wrong'
    record(word, result) {
      const w = data.words[word] ??= { tries: 0, correct: 0, almost: 0, wrong: 0, last: null, lastResult: null };
      w.tries++;
      w[result]++;
      w.last = Date.now();
      w.lastResult = result;
      save();
      if (sync) report(sync.saveWord(word, w));
      changed();
    },
    get: word => data.words[word] || null,
    all: () => JSON.parse(JSON.stringify(data.words)),
    owner: () => data.uid,
    clear() {
      data.words = {};
      save();
      if (sync) report(sync.saveAll({}));
      changed();
    },
    // 로그인·로그아웃할 때 account.js가 부름
    replace(words, uid) { data = { uid, words }; save(); changed(); },
    setSync(s) { sync = s; },
    onChange(fn) { listeners.push(fn); },
  };
})();
