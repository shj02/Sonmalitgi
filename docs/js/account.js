// 로그인 (Firebase Authentication, 구글 계정) + 학습 기록을 계정에 저장 (Firestore: users/{uid})
// firebaseConfig는 원래 웹페이지에 공개되는 값이라 여기 둬도 됨.
// 다른 사람 기록을 못 보게 막는 건 Firestore 보안 규칙이 함 (본인 uid 문서만 읽고 쓰기)
import { initializeApp } from 'https://www.gstatic.com/firebasejs/10.12.2/firebase-app.js';
import { getAuth, GoogleAuthProvider, signInWithPopup, signOut, onAuthStateChanged }
  from 'https://www.gstatic.com/firebasejs/10.12.2/firebase-auth.js';
import { getFirestore, doc, getDoc, setDoc } from 'https://www.gstatic.com/firebasejs/10.12.2/firebase-firestore.js';

const firebaseConfig = {
  apiKey: 'AIzaSyAAmXyhkkBIYvq_VUcYhpy63oSFt1YQN7Y',
  authDomain: 'sonmalitgi.firebaseapp.com',
  projectId: 'sonmalitgi',
  storageBucket: 'sonmalitgi.firebasestorage.app',
  messagingSenderId: '970952570062',
  appId: '1:970952570062:web:183224f5424d0453820c9f',
};

const app = initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app);

// 같은 단어 기록 두 개를 합침 (로그인 전에 이 브라우저에서 한 연습을 계정 기록에 더함)
function mergeWords(a, b) {
  const out = JSON.parse(JSON.stringify(a));
  for (const [word, w] of Object.entries(b)) {
    const o = out[word];
    if (!o) { out[word] = w; continue; }
    for (const k of ['tries', 'correct', 'almost', 'wrong']) o[k] = (o[k] || 0) + (w[k] || 0);
    if ((w.last || 0) > (o.last || 0)) { o.last = w.last; o.lastResult = w.lastResult; }
  }
  return out;
}

const tell = detail => window.dispatchEvent(new CustomEvent('account', { detail }));

onAuthStateChanged(auth, async user => {
  if (!user) {
    Progress.setSync(null);
    if (Progress.owner()) Progress.replace({}, null);       // 로그아웃하면 이 컴퓨터에 남은 계정 기록은 지움
    tell({ user: null });
    return;
  }
  const info = { name: user.displayName || '', email: user.email || '' };
  tell({ user: info, loading: true });
  try {
    const ref = doc(db, 'users', user.uid);
    const snap = await getDoc(ref);
    let words = snap.exists() ? (snap.data().words || {}) : {};
    const local = Progress.all();
    if (!Progress.owner() && Object.keys(local).length) {     // 로그인 전 기록 → 계정으로 옮김
      words = mergeWords(words, local);
      await setDoc(ref, { words, updatedAt: Date.now() });
    }
    Progress.replace(words, user.uid);
    Progress.setSync({
      saveWord: (word, w) => setDoc(ref, { words: { [word]: w }, updatedAt: Date.now() }, { merge: true }),
      saveAll: all => setDoc(ref, { words: all, updatedAt: Date.now() }),
    });
    tell({ user: info });
  } catch (e) {
    console.warn('계정 기록을 불러오지 못했어요', e);
    tell({ user: info, error: '계정 기록을 불러오지 못했어요. 이 브라우저에만 저장할게요' });
  }
});

window.Account = {
  login: () => signInWithPopup(auth, new GoogleAuthProvider()),
  logout: () => signOut(auth),
};
tell({ ready: true });
