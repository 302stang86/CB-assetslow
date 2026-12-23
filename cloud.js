// Private cloud collection (Firebase). The config below is not a secret: access is
// controlled by the Firestore security rules, which allow only the owner's account.
import { initializeApp } from 'https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js';
import { getAuth, onAuthStateChanged, signInWithEmailAndPassword, signOut } from 'https://www.gstatic.com/firebasejs/13.5.1/firebase-auth.js';
import { getFirestore, collection, doc, getDoc, getDocs, setDoc, Bytes } from 'https://www.gstatic.com/firebasejs/13.5.1/firebase-firestore-lite.js';

const app = initializeApp({
  apiKey: 'AIzaSyDXyVFyAkzF7CGvgW5Ao-wsR7Rv5l5t26g',
  authDomain: 'mitchell-games.firebaseapp.com',
  projectId: 'mitchell-games',
  storageBucket: 'mitchell-games.firebasestorage.app',
  messagingSenderId: '376558343465',
  appId: '1:376558343465:web:1a7c1e9addca96a9561338',
});
const auth = getAuth(app), db = getFirestore(app);
const CHUNK = 900000; // a Firestore document holds at most 1 MiB

export const onUser = (fn) => onAuthStateChanged(auth, fn);
export const signIn = (email, password) => signInWithEmailAndPassword(auth, email, password);
export const signOutUser = () => signOut(auth);

export async function listModels() {
  return (await getDocs(collection(db, 'assetModels'))).docs.map(d => ({ key: d.id, ...d.data() }));
}

// Pieces are written first and the listing last, so an interrupted upload never appears.
export async function saveModel(key, info, blob) {
  const data = new Uint8Array(await blob.arrayBuffer());
  const chunks = Math.ceil(data.length / CHUNK);
  for (let i = 0; i < chunks; i++) {
    await setDoc(doc(db, 'assetModels', key, 'chunks', String(i)), { data: Bytes.fromUint8Array(data.subarray(i * CHUNK, (i + 1) * CHUNK)) });
  }
  await setDoc(doc(db, 'assetModels', key), { ...info, chunks, size: data.length });
}

export async function loadModel(key, chunks) {
  const parts = await Promise.all(Array.from({ length: chunks }, (_, i) => getDoc(doc(db, 'assetModels', key, 'chunks', String(i)))));
  return new Blob(parts.map(p => p.data().data.toUint8Array()), { type: 'model/gltf-binary' });
}
