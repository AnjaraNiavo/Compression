"""
Compression WAV → MP3 en Python (volume préservé)
"""

import numpy as np
import wave
import heapq
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, List


# ─────────────────────────────────────────────
# VÉRIFICATION FFMPEG
# ─────────────────────────────────────────────

def verifier_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"],
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,
                       check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


# ─────────────────────────────────────────────
# ÉTAPE 1 : Lecture WAV (8, 16, 24, 32 bits)
# ─────────────────────────────────────────────

def lire_audio_brut(chemin: str) -> tuple[np.ndarray, int]:
    with wave.open(chemin, 'rb') as w:
        n_canaux = w.getnchannels()
        octets   = w.getsampwidth()
        taux     = w.getframerate()
        n_frames = w.getnframes()
        raw      = w.readframes(n_frames)

    bits = octets * 8

    if octets == 1:
        ech = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        ech = (ech - 128.0) / 128.0

    elif octets == 2:
        ech = np.frombuffer(raw, dtype='<i2').astype(np.float64) / 32768.0

    elif octets == 3:
        r   = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        i32 = (r[:,0].astype(np.int32)
               | (r[:,1].astype(np.int32) << 8)
               | (r[:,2].astype(np.int32) << 16))
        i32[i32 >= 0x800000] -= 0x1000000
        ech = i32.astype(np.float64) / 8388608.0

    elif octets == 4:
        ech = np.frombuffer(raw, dtype='<f4').astype(np.float64)
        if ech.max() > 2.0 or ech.min() < -2.0:
            ech = np.frombuffer(raw, dtype='<i4').astype(np.float64) / 2147483648.0

    else:
        raise ValueError(f"Format {bits} bits non supporté.")

    if n_canaux == 2:
        ech = ech.reshape(-1, 2).mean(axis=1)

    print(f"[1] Chargé : {n_frames} frames, {taux} Hz, {bits} bits, "
          f"{n_canaux} canal(aux)")
    return ech, taux


# ─────────────────────────────────────────────
# ÉTAPE 2 : Découpage en blocs (avec padding)
# ─────────────────────────────────────────────

TAILLE = 2048
PAS    = TAILLE // 2

def decouper(ech: np.ndarray) -> list[np.ndarray]:
    if len(ech) < TAILLE:
        padding = TAILLE - len(ech)
        ech = np.pad(ech, (0, padding), mode='constant', constant_values=0.0)
        print(f"[2] Signal trop court : padding de {padding} échantillons ajouté.")

    fenetre = np.hanning(TAILLE)
    blocs   = []
    for i in range(0, len(ech) - TAILLE + 1, PAS):
        blocs.append(ech[i:i+TAILLE] * fenetre)
    print(f"[2] {len(blocs)} blocs de {TAILLE} échantillons")
    return blocs


# ─────────────────────────────────────────────
# ÉTAPE 3 : FFT (complexes)
# ─────────────────────────────────────────────

def fft_blocs(blocs: list[np.ndarray]) -> list[np.ndarray]:
    spectres = [np.fft.rfft(b) for b in blocs]
    print(f"[3] FFT : {len(spectres)} spectres, {spectres[0].shape[0]} bins")
    return spectres


# ─────────────────────────────────────────────
# ÉTAPE 4 : Modèle psychoacoustique (VECTORISÉ)
# ─────────────────────────────────────────────

BARK = np.array([
    (0,100),(100,200),(200,300),(300,400),(400,510),(510,630),
    (630,770),(770,920),(920,1080),(1080,1270),(1270,1480),
    (1480,1720),(1720,2000),(2000,2320),(2320,2700),(2700,3150),
    (3150,3700),(3700,4400),(4400,5300),(5300,6400),(6400,7700),
    (7700,9500),(9500,12000),(12000,15500),(15500,20000),
])

def seuils_masquage(spectres: list[np.ndarray], taux: int) -> list[np.ndarray]:
    # Pré-calculs indépendants du bloc
    freqs = np.fft.rfftfreq(TAILLE, 1.0 / taux)
    n_freq = len(freqs)
    
    # Masques booléens pour chaque bande Bark (shape: n_bandes x n_freq)
    n_bandes = len(BARK)
    band_mask = np.zeros((n_bandes, n_freq), dtype=bool)
    for i, (fb, fh) in enumerate(BARK):
        band_mask[i] = (freqs >= fb) & (freqs < fh)
    
    # Seuil d'audibilité (ATH) pour chaque fréquence
    ath = np.zeros(n_freq)
    fk = freqs / 1000.0
    pos = fk > 0
    ath[pos] = (3.64 * fk[pos]**-0.8
                - 6.5 * np.exp(-0.6 * (fk[pos] - 3.3)**2)
                + 1e-3 * fk[pos]**4)
    ath[freqs == 0] = 0.0  # DC
    
    # Pour chaque spectre, déterminer à quelle bande appartient chaque fréquence
    band_idx = np.zeros(n_freq, dtype=int)
    for i, (fb, fh) in enumerate(BARK):
        band_idx[(freqs >= fb) & (freqs < fh)] = i
    
    seuils = []
    for sp in spectres:
        mag2 = np.abs(sp) ** 2
        eb = np.array([np.sum(mag2[band_mask[i]]) for i in range(n_bandes)])
        seuil_masque = np.sqrt(eb[band_idx]) * 0.15
        s = np.maximum(ath, seuil_masque)
        seuils.append(s)
    
    print(f"[4] Seuils psychoacoustiques calculés pour {len(seuils)} blocs")
    return seuils


# ─────────────────────────────────────────────
# ÉTAPE 5 : Quantification adaptative (volume préservé)
# ─────────────────────────────────────────────

BITS_MAX = 16

def quantifier(spectres, seuils, qualite=0.5):
    """
    qualite : float entre 0.0 (compression maximale) et 1.0 (quasi sans perte).
    Retourne : (mags_q, phases, bits_all, vmax_blocs)
    """
    mags_q = []
    phases = []
    bits_all = []
    vmax_blocs = []          # Liste des amplitudes maximales par bloc
    total_coeffs = 0
    total_nonzero = 0

    facteur_seuil = max(0.01, 1.0 - qualite) + 1e-12
    bits_min = max(2, int(qualite * BITS_MAX * 0.6))

    for sp, seuil in zip(spectres, seuils):
        mag = np.abs(sp)
        phase = np.angle(sp)
        phases.append(phase)

        seuil_adj = seuil * facteur_seuil + 1e-12
        smr = np.zeros_like(mag)
        pos = seuil_adj > 0
        smr[pos] = 20 * np.log10(mag[pos] / seuil_adj[pos])
        smr = np.clip(smr, 0, 80)
        
        bits = np.round(smr / 80.0 * BITS_MAX).astype(int)
        seuil_mag = np.mean(mag) * 0.005
        mask_actif = mag > seuil_mag
        bits = np.where(mask_actif & (bits < bits_min), bits_min, bits)
        bits = np.clip(bits, 0, BITS_MAX)
        
        vmax_bloc = mag.max()
        if vmax_bloc == 0:
            vmax_bloc = 1.0
        vmax_blocs.append(vmax_bloc)
        
        q = np.zeros_like(mag, dtype=np.int32)
        mask_pos = bits > 0
        if mask_pos.any():
            niveaux = 2 ** bits[mask_pos]
            q[mask_pos] = np.clip(mag[mask_pos] / vmax_bloc * (niveaux - 1),
                                  0, niveaux - 1).astype(np.int32)
        
        mags_q.append(q)
        bits_all.append(bits)
        total_coeffs += len(mag)
        total_nonzero += np.sum(bits > 0)
    
    print(f"[5] Quantification : {len(mags_q)} blocs, "
          f"{total_nonzero}/{total_coeffs} coefficients non nuls "
          f"({100*total_nonzero/total_coeffs:.1f}%)")
    return mags_q, phases, bits_all, vmax_blocs


# ─────────────────────────────────────────────
# ÉTAPE 6 : Codage Huffman
# ─────────────────────────────────────────────

@dataclass(order=True)
class Noeud:
    freq: int
    sym:  Any = field(compare=False, default=None)
    g:    Any = field(compare=False, default=None)
    d:    Any = field(compare=False, default=None)

def codes_huffman(mags_q):
    tous = np.concatenate(mags_q).tolist()
    freq = Counter(map(int, tous))
    if len(freq) == 1:
        return {next(iter(freq)): "0"}
    tas = [Noeud(freq=f, sym=s) for s, f in freq.items()]
    heapq.heapify(tas)
    while len(tas) > 1:
        g, d = heapq.heappop(tas), heapq.heappop(tas)
        heapq.heappush(tas, Noeud(freq=g.freq+d.freq, g=g, d=d))
    codes = {}
    def parcourir(n, p=""):
        if n.sym is not None:
            codes[n.sym] = p or "0"
        else:
            parcourir(n.g, p+"0")
            parcourir(n.d, p+"1")
    parcourir(tas[0])
    return codes

def encoder(mags_q, codes):
    bits, longueurs = [], []
    for bloc in mags_q:
        b = "".join(codes[int(c)] for c in bloc)
        bits.append(b)
        longueurs.append(len(b))
    bs = "".join(bits)
    print(f"[6] Huffman : {len(bs):,} bits encodés")
    return bs, longueurs

def decoder(bs, longueurs, inv):
    blocs, pos = [], 0
    for lg in longueurs:
        seg, res, buf = bs[pos:pos+lg], [], ""
        for bit in seg:
            buf += bit
            if buf in inv:
                res.append(inv[buf])
                buf = ""
        blocs.append(np.array(res, dtype=np.int32))
        pos += lg
    return blocs


# ─────────────────────────────────────────────
# ÉTAPE 7 : IFFT + Overlap-Add → WAV → MP3 (volume préservé)
# ─────────────────────────────────────────────

def reconstruire_et_encoder_mp3(
    bs, longueurs, codes, phases, vmax_blocs, bits_all,
    taux, n_original, chemin_mp3, bitrate="128k",
    gain_db=0.0
):
    print("[7] Reconstruction IFFT + overlap-add...")

    inv = {v: int(k) for k, v in codes.items()}
    mags_q = decoder(bs, longueurs, inv)

    signal = np.zeros(n_original + TAILLE)
    somme_fenetres = np.zeros_like(signal)
    fen = np.hanning(TAILLE)

    for i, (mq, ph, bits_bloc, vmax_bloc) in enumerate(zip(mags_q, phases, bits_all, vmax_blocs)):
        scale = np.zeros_like(bits_bloc, dtype=np.float64)
        mask = bits_bloc > 0
        if mask.any():
            # Restauration de l'amplitude réelle du bloc
            scale[mask] = vmax_bloc / (2.0**bits_bloc[mask] - 1.0)
        mag = mq.astype(np.float64) * scale
        spec = mag * np.exp(1j * ph)
        bloc = np.fft.irfft(spec, n=TAILLE)
        bloc *= fen
        debut = i * PAS
        signal[debut:debut+TAILLE] += bloc
        somme_fenetres[debut:debut+TAILLE] += fen ** 2

    signal = signal[:n_original]
    somme_fenetres = somme_fenetres[:n_original]
    signal = np.divide(signal, somme_fenetres,
                       out=np.zeros_like(signal),
                       where=(somme_fenetres > 1e-12))
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

    # Aucune normalisation crête : on conserve le volume original
    # On applique simplement le gain demandé (par défaut 0 dB)
    if gain_db != 0.0:
        facteur_gain = 10.0 ** (gain_db / 20.0)
        signal *= facteur_gain
        # Écrêtage pour éviter la saturation (si le gain dépasse)
        signal = np.clip(signal, -1.0, 1.0)

    # Conversion en int16 (échelle maximale -32768..32767)
    ech_int = (signal * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        chemin_tmp = tmp.name

    with wave.open(chemin_tmp, 'wb') as wout:
        wout.setnchannels(1)
        wout.setsampwidth(2)
        wout.setframerate(taux)
        wout.writeframes(ech_int.tobytes())

    print(f"[7] Encodage MP3 ({bitrate})...")
    try:
        subprocess.run([
            "ffmpeg", "-y",
            "-i", chemin_tmp,
            "-codec:a", "libmp3lame",
            "-b:a", bitrate,
            chemin_mp3
        ], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print("Erreur ffmpeg :")
        print(e.stderr)
        os.remove(chemin_tmp)
        raise

    os.remove(chemin_tmp)

    taille = os.path.getsize(chemin_mp3)
    print(f"[7] MP3 écrit : '{chemin_mp3}' ({taille/1024:.1f} Ko)")
    return taille


# ─────────────────────────────────────────────
# PIPELINE COMPLET
# ─────────────────────────────────────────────

def compresser(source: str, sortie: str, bitrate: str = "256k",
               qualite: float = 0.7, gain_db: float = 0.0):
    print("=" * 55)
    print(f"  COMPRESSION WAV → MP3 (qualité {qualite:.1f}, gain {gain_db:+.1f} dB)")
    print("=" * 55)

    ech, taux  = lire_audio_brut(source)
    n_original = len(ech)
    taille_ori = os.path.getsize(source)

    blocs       = decouper(ech)
    spectres    = fft_blocs(blocs)
    seuils      = seuils_masquage(spectres, taux)
    mags_q, phases, bits_all, vmax_blocs = quantifier(spectres, seuils, qualite)
    codes       = codes_huffman(mags_q)
    bs, longueurs = encoder(mags_q, codes)
    taille_mp3  = reconstruire_et_encoder_mp3(
                     bs, longueurs, codes, phases, vmax_blocs, bits_all,
                     taux, n_original, sortie, bitrate,
                     gain_db=gain_db)

    ratio = taille_ori / max(taille_mp3, 1)
    print("-" * 55)
    print(f"  WAV original : {taille_ori/1024:.1f} Ko")
    print(f"  MP3 compressé : {taille_mp3/1024:.1f} Ko")
    print(f"  Ratio         : {ratio:.2f}x")
    print("=" * 55)
    print("Terminé — ouvre le fichier MP3 dans n'importe quel lecteur.")


# ─────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  COMPRESSION WAV → MP3")
    print("=" * 55)

    if not verifier_ffmpeg():
        print("\nERREUR : ffmpeg n'est pas installé ou introuvable.")
        print("Installe-le avec : winget install ffmpeg")
        print("Puis redémarre le terminal.")
        exit(1)

    source = input("\nChemin du fichier WAV à compresser\n> ").strip()
    if not source or not os.path.exists(source):
        print("Fichier introuvable.")
        exit(1)

    sortie = input("\nChemin du fichier MP3 de sortie\n> ").strip()
    if sortie == "":
        base   = os.path.splitext(os.path.basename(source))[0]
        rep    = os.path.dirname(source)
        sortie = os.path.join(rep, base + ".mp3") if rep else base + ".mp3"
        print(f"  → Sortie : {sortie}")
    else:
        racine, ext = os.path.splitext(sortie)
        if ext.lower() != ".mp3":
            sortie = racine + ".mp3"
            print(f"  → Extension corrigée en .mp3 : {sortie}")

    qualite_str = input("\nQualité (0.0 = compression max, 1.0 = qualité max, défaut 0.7) : ").strip()
    if qualite_str == "":
        qualite = 0.7
    else:
        try:
            qualite = float(qualite_str)
            qualite = max(0.0, min(1.0, qualite))
        except ValueError:
            print("Valeur invalide, utilisation de la qualité 0.7")
            qualite = 0.7

    gain_str = input("\nGain de sortie (dB, ex: 3.0 pour +3dB, défaut 0) : ").strip()
    if gain_str == "":
        gain_db = 0.0
    else:
        try:
            gain_db = float(gain_str)
        except ValueError:
            print("Valeur invalide, gain = 0 dB")
            gain_db = 0.0

    print()
    compresser(source, sortie, qualite=qualite, gain_db= gain_db)