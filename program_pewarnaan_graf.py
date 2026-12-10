from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data_krs_2025_2026.csv"
GROUPS = {"A": "2025 Kom A", "B": "2025 Kom B", "C": "2026 Kom A", "D": "2026 Kom B"}
SCENARIOS = {**{k: (k,) for k in GROUPS}, "gabungan": tuple(GROUPS)}


@dataclass(frozen=True)
class Kegiatan:
    id_kegiatan: str
    kelompok: str
    stambuk: int
    kom: str
    kode_mk: str
    mata_kuliah: str
    sks: int
    kelas_krs: str
    dosen: str
    pengajar_key: Tuple[str, ...]
    hari: str
    mulai: str
    selesai: str
    ruangan_krs: str


@dataclass
class Graf:
    simpul: List[str]
    tetangga: Dict[str, Set[str]]
    sisi: List[Tuple[str, str]]
    alasan: Dict[Tuple[str, str], str]


@dataclass
class Hasil:
    algoritma: str
    warna: Dict[str, int]
    hitungan: Dict[str, int]
    jejak: List[dict]
    uji_batas_warna: List[dict]

    @property
    def jumlah_warna(self) -> int:
        return len(set(self.warna.values()))


def cetak_judul(judul: str, lebar: int = 69) -> None:
    garis = "=" * lebar
    print(f"\n{garis}")
    print(judul.center(lebar))
    print(garis)


def cetak_ringkasan_algoritma(hasil: Dict[str, Hasil]) -> None:
    header = f"{'Algoritma':<18} {'Warna':>7} {'Percobaan':>11} {'Uji tetangga':>15} {'Status':>8}"
    print(header)
    print("-" * len(header))
    for nama, h in hasil.items():
        print(
            f"{nama:<18} {h.jumlah_warna:>7} "
            f"{h.hitungan.get('percobaan_warna', 0):>11} "
            f"{h.hitungan.get('pemeriksaan_warna_tetangga', 0):>15} "
            f"{'VALID':>8}"
        )


def baca_krs(lokasi: Path) -> List[Kegiatan]:
    """Muat CSV yang dapat diedit; cek struktur dan keunikan entri."""
    if not lokasi.is_file():
        raise FileNotFoundError(f"Data KRS tidak ditemukan: {lokasi}")
    rows: List[Kegiatan] = []
    with lokasi.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = set(Kegiatan.__dataclass_fields__)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV perlu kolom: {', '.join(sorted(required))}")
        for line_number, row in enumerate(reader, 2):
            try:
                item = Kegiatan(
                    id_kegiatan=row["id_kegiatan"].strip(),
                    kelompok=row["kelompok"].strip().upper(),
                    stambuk=int(row["stambuk"]),
                    kom=row["kom"].strip().upper(),
                    kode_mk=row["kode_mk"].strip(),
                    mata_kuliah=row["mata_kuliah"].strip(),
                    sks=int(row["sks"]),
                    kelas_krs=row["kelas_krs"].strip(),
                    dosen=row["dosen"].strip(),
                    pengajar_key=tuple(k.strip().lower() for k in row["pengajar_key"].split(";") if k.strip()),
                    hari=row["hari"].strip(),
                    mulai=row["mulai"].strip(),
                    selesai=row["selesai"].strip(),
                    ruangan_krs=row["ruangan_krs"].strip(),
                )
            except (TypeError, ValueError, AttributeError, KeyError) as e:
                raise ValueError(f"Baris CSV {line_number} bermasalah: {e}") from e
            if not item.id_kegiatan or not item.pengajar_key or not item.mata_kuliah:
                raise ValueError(f"Baris CSV {line_number}: ID, mata kuliah, dan dosen wajib terisi")
            if item.kelompok not in GROUPS:
                raise ValueError(f"Baris CSV {line_number}: kelompok mesti A, B, C atau D")
            if item.sks <= 0 or item.mulai >= item.selesai:
                raise ValueError(f"Baris CSV {line_number}: SKS atau interval waktu tidak sah")
            rows.append(item)
    ids = [r.id_kegiatan for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Terdapat id_kegiatan berulang pada CSV")
    return sorted(rows, key=lambda r: r.id_kegiatan)


def buat_graf(kegiatan: List[Kegiatan]) -> Graf:
    """Graf tak berarah; sisi tidak ditentukan oleh bentrokan jam KRS asal."""
    tetangga = {k.id_kegiatan: set() for k in kegiatan}
    alasan = {}
    for a, b in combinations(kegiatan, 2):
        alasan_pasangan = []
        if a.kelompok == b.kelompok:
            alasan_pasangan.append("Satu dokumen KRS (mahasiswa yang sama)")
        pengajar_sama = sorted(set(a.pengajar_key) & set(b.pengajar_key))
        if pengajar_sama:
            alasan_pasangan.append("Dosen sama: " + ", ".join(pengajar_sama))
        if alasan_pasangan:
            tetangga[a.id_kegiatan].add(b.id_kegiatan)
            tetangga[b.id_kegiatan].add(a.id_kegiatan)
            alasan[(a.id_kegiatan, b.id_kegiatan)] = "; ".join(alasan_pasangan)
    return Graf(
        simpul=[k.id_kegiatan for k in kegiatan],
        tetangga=tetangga,
        sisi=sorted(alasan),
        alasan=alasan,
    )


def uji_aman(v: str, kandidat: int, terwarna: Dict[str, int], graf: Graf, hitung: Counter) -> bool:
    """Periksa warna tetangga yang SUDAH mendapat warna, dengan berhenti saat konflik."""
    for tetangga in sorted(graf.tetangga[v]):
        if tetangga in terwarna:
            hitung["pemeriksaan_warna_tetangga"] += 1
            if terwarna[tetangga] == kandidat:
                return False
    return True


def greedy_coloring(graf: Graf) -> Hasil:
    """First-fit dengan urutan ID naik, tanpa pencarian ulang."""
    warna: Dict[str, int] = {}
    hitung: Counter = Counter()
    jejak: List[dict] = []
    for step, v in enumerate(graf.simpul, 1):
        sebelum = hitung.copy()
        kandidat = 1
        while True:
            hitung["percobaan_warna"] += 1
            if uji_aman(v, kandidat, warna, graf, hitung):
                warna[v] = kandidat
                break
            kandidat += 1
        jejak.append({
            "langkah": step, "simpul": v, "slot": kandidat,
            "percobaan_warna": hitung["percobaan_warna"] - sebelum["percobaan_warna"],
            "pemeriksaan_warna": hitung["pemeriksaan_warna_tetangga"] - sebelum["pemeriksaan_warna_tetangga"],
        })
    return Hasil("Greedy Coloring", warna, dict(hitung), jejak, [])


def dsatur_coloring(graf: Graf) -> Hasil:
    """Saturasi tertinggi, lalu derajat ASLI tertinggi, kemudian ID terkecil."""
    warna: Dict[str, int] = {}
    hitung: Counter = Counter()
    jejak: List[dict] = []
    for step in range(1, len(graf.simpul) + 1):
        sebelum = hitung.copy()
        kandidat_simpul = []
        for v in graf.simpul:
            if v in warna:
                continue
            warna_tetangga = set()
            for u in graf.tetangga[v]:
                # Semua entri tetangga yang dibaca, termasuk yang belum diwarnai.
                hitung["pemeriksaan_saturasi"] += 1
                if u in warna:
                    warna_tetangga.add(warna[u])
            kandidat_simpul.append((v, len(warna_tetangga), len(graf.tetangga[v])))
        terbaik = kandidat_simpul[0]
        for item in kandidat_simpul[1:]:
            hitung["perbandingan_prioritas"] += 1
            if (-item[1], -item[2], item[0]) < (-terbaik[1], -terbaik[2], terbaik[0]):
                terbaik = item
        v, saturasi, derajat = terbaik
        kandidat_warna = 1
        while True:
            hitung["percobaan_warna"] += 1
            if uji_aman(v, kandidat_warna, warna, graf, hitung):
                warna[v] = kandidat_warna
                break
            kandidat_warna += 1
        jejak.append({
            "langkah": step, "simpul": v, "saturasi": saturasi, "derajat": derajat,
            "slot": kandidat_warna,
            "percobaan_warna": hitung["percobaan_warna"] - sebelum["percobaan_warna"],
            "pemeriksaan_warna": hitung["pemeriksaan_warna_tetangga"] - sebelum["pemeriksaan_warna_tetangga"],
            "pemeriksaan_saturasi": hitung["pemeriksaan_saturasi"] - sebelum["pemeriksaan_saturasi"],
            "perbandingan_prioritas": hitung["perbandingan_prioritas"] - sebelum["perbandingan_prioritas"],
        })
    return Hasil("DSATUR Coloring", warna, dict(hitung), jejak, [])


def batas_bawah_klik_krs(kegiatan: List[Kegiatan], graf: Graf) -> int:
    """Bukti batas bawah: satu KRS berisi klik (semua simpul saling bertetangga)."""
    per_kelompok: Dict[str, List[str]] = {g: [] for g in GROUPS}
    for k in kegiatan:
        per_kelompok[k.kelompok].append(k.id_kegiatan)
    for ids in per_kelompok.values():
        for a, b in combinations(ids, 2):
            if b not in graf.tetangga[a]:
                raise AssertionError("KRS tidak membentuk klik sesuai aturan konflik")
    return max((len(ids) for ids in per_kelompok.values()), default=0)


def backtracking_coloring(graf: Graf, batas_bawah: int) -> Hasil:
    """Uji nilai k mulai dari batas bawah yang TERBUKTI sampai pewarnaan valid."""
    hitung: Counter = Counter()
    log_percobaan: List[dict] = []
    rekam_batas: List[dict] = []
    semua_id = graf.simpul
    n = len(semua_id)
    warna_hasil: Dict[str, int] = {}

    for k in range(max(1, batas_bawah), n + 1):
        warna: Dict[str, int] = {}
        sebelum_k = hitung.copy()
        def coba(indeks: int) -> bool:
            hitung["panggilan_rekursif"] += 1
            if indeks == n:
                return True
            v = semua_id[indeks]
            for kandidat in range(1, k + 1):
                sebelum = hitung["pemeriksaan_warna_tetangga"]
                hitung["percobaan_warna"] += 1
                aman = uji_aman(v, kandidat, warna, graf, hitung)
                log_percobaan.append({
                    "k": k, "langkah": len(log_percobaan) + 1,
                    "simpul": v, "warna_dicoba": kandidat,
                    "keputusan": "dipilih sementara" if aman else "ditolak karena konflik",
                    "pemeriksaan_warna": hitung["pemeriksaan_warna_tetangga"] - sebelum,
                })
                if aman:
                    warna[v] = kandidat
                    if coba(indeks + 1):
                        return True
                    warna.pop(v)
                    hitung["pembatalan_warna"] += 1
                    log_percobaan.append({
                        "k": k, "langkah": len(log_percobaan) + 1,
                        "simpul": v, "warna_dicoba": kandidat,
                        "keputusan": "dibatalkan", "pemeriksaan_warna": 0,
                    })
            return False
        berhasil = coba(0)
        rekam_batas.append({
            "batas_k": k, "valid": berhasil,
            "percobaan_warna": hitung["percobaan_warna"] - sebelum_k["percobaan_warna"],
            "pemeriksaan_warna": hitung["pemeriksaan_warna_tetangga"] - sebelum_k["pemeriksaan_warna_tetangga"],
        })
        if berhasil:
            warna_hasil = warna.copy()
            break
    else:
        raise AssertionError("Tidak ada solusi untuk k hingga n; ada kesalahan implementasi")
    return Hasil("Backtracking Coloring", warna_hasil, dict(hitung), log_percobaan, rekam_batas)


def verifikasi_pewarnaan(graf: Graf, warna: Dict[str, int]) -> dict:
    """Pemeriksaan independen: setiap simpul berwarna dan setiap sisi berbeda warna."""
    belum = set(graf.simpul) - set(warna)
    tidak_sah = {v: c for v, c in warna.items() if v not in graf.tetangga or not isinstance(c, int) or c <= 0}
    bentrok = [(a, b) for a, b in graf.sisi if a in warna and b in warna and warna[a] == warna[b]]
    return {
        "valid": not belum and not tidak_sah and not bentrok,
        "simpul_tanpa_warna": sorted(belum),
        "nilai_warna_tidak_sah": tidak_sah,
        "sisi_berkonflik": bentrok,
        "sisi_diperiksa": len(graf.sisi),
    }


def simpan_csv(lokasi: Path, baris: List[dict], fieldnames: List[str]) -> None:
    with lokasi.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(baris)


def simpan_dot(lokasi: Path, graf: Graf, kegiatan: List[Kegiatan], warna: Dict[str, int]) -> None:
    """Berkas .dot dapat divisualisasikan dengan Graphviz jika tersedia."""
    by_id = {k.id_kegiatan: k for k in kegiatan}
    palette = ["#FADBD8", "#D6EAF8", "#D5F5E3", "#FCF3CF", "#E8DAEF", "#FDEBD0",
               "#D1F2EB", "#E5E7E9", "#F5CBA7", "#AED6F1", "#F9E79F", "#D7BDE2", "#A3E4D7"]
    lines = ['graph Konflik {', '  graph [overlap=false, splines=true];',
             '  node [shape=circle, style=filled, fontname="Arial", fontsize=10, fontcolor=black];',
             '  edge [color="#777777"];']
    for v in graf.simpul:
        k = by_id[v]
        c = warna[v]
        label = f"{v}\\nS{c}"
        lines.append(f'  "{v}" [label="{label}", fillcolor="{palette[(c-1)%len(palette)]}", tooltip="{k.kode_mk}"];')
    for a, b in graf.sisi:
        lines.append(f'  "{a}" -- "{b}";')
    lines.append('}')
    lokasi.write_text('\n'.join(lines) + '\n', encoding="utf-8")


def analisis_skenario(skenario: str, semua: List[Kegiatan], out: Path, rincian: bool = False) -> dict:
    kegiatan = [k for k in semua if k.kelompok in SCENARIOS[skenario]]
    if not kegiatan:
        raise ValueError(f"Skenario {skenario} tidak mempunyai kegiatan pada CSV")
    graf = buat_graf(kegiatan)
    bawah = batas_bawah_klik_krs(kegiatan, graf)
    hasil = {
        "Greedy": greedy_coloring(graf),
        "Backtracking": backtracking_coloring(graf, bawah),
        "DSATUR": dsatur_coloring(graf),
    }
    status = {nama: verifikasi_pewarnaan(graf, h.warna) for nama, h in hasil.items()}
    if not all(s["valid"] for s in status.values()):
        raise AssertionError(f"Hasil pewarnaan tidak sah untuk {skenario}: {status}")
    jumlah = {nama: r.jumlah_warna for nama, r in hasil.items()}
    if jumlah["Backtracking"] != min(jumlah.values()):
        raise AssertionError("Backtracking semestinya membuktikan jumlah warna minimum")
    def simpan_laporan_hasil() -> None:
        out.mkdir(parents=True, exist_ok=True)
        prefix = f"{skenario}_"
        simpan_csv(out / f"{prefix}sisi_konflik.csv", [
            {"simpul_1": a, "simpul_2": b, "penyebab": graf.alasan[(a, b)]}
            for a, b in graf.sisi
        ], ["simpul_1", "simpul_2", "penyebab"])
        indeks = {r.id_kegiatan: r for r in kegiatan}
        for nama, h in hasil.items():
            key = nama.lower()
            simpan_csv(out / f"{prefix}slot_{key}.csv", [
                {
                    "id_kegiatan": id_, "kode_mk": indeks[id_].kode_mk,
                    "mata_kuliah": indeks[id_].mata_kuliah, "kelompok": indeks[id_].kelompok,
                    "kelas_krs": indeks[id_].kelas_krs, "dosen": indeks[id_].dosen,
                    "slot_abstrak": f"S{h.warna[id_]}",
                }
                for id_ in graf.simpul
            ], ["id_kegiatan", "kode_mk", "mata_kuliah", "kelompok", "kelas_krs", "dosen", "slot_abstrak"])
            if h.jejak:
                kolom = list(dict.fromkeys(col for item in h.jejak for col in item))
                simpan_csv(out / f"{prefix}jejak_{key}.csv", h.jejak, kolom)
            simpan_dot(out / f"{prefix}graf_{key}.dot", graf, kegiatan, h.warna)
        with (out / f"{prefix}laporan.json").open("w", encoding="utf-8") as f:
            json.dump({
                "skenario": skenario,
                "sumber": "Empat KRS contoh: 2025 Kom A/B, 2026 Kom A/B",
                "metode": "Satu simpul per entri KRS; konflik jika KRS sama atau dosen sama",
                "jumlah_simpul": len(graf.simpul), "jumlah_sisi": len(graf.sisi),
                "batas_bawah_dari_klik_krs": bawah,
                "hasil": {nama: {"jumlah_warna": h.jumlah_warna,
                    "warna": h.warna, "operasi": h.hitungan,
                    "verifikasi": status[nama], "uji_batas_warna": h.uji_batas_warna}
                    for nama, h in hasil.items()},
            }, f, ensure_ascii=False, indent=2)
    simpan_laporan_hasil()

    cetak_judul(
        f"SKENARIO {skenario.upper()} | "
        f"SIMPUL {len(graf.simpul)} | SISI {len(graf.sisi)}"
    )
    print(f"Batas bawah terbukti: {bawah} slot")
    cetak_ringkasan_algoritma(hasil)
    for nama, h in hasil.items():
        if nama == "DSATUR":
            print(
                f"  [DSATUR] Pemeriksaan saturasi: "
                f"{h.hitungan.get('pemeriksaan_saturasi', 0)} | "
                f"perbandingan prioritas: "
                f"{h.hitungan.get('perbandingan_prioritas', 0)}"
            )
        if nama == "Backtracking":
            print(
                f"  [Backtracking] Rekursi: "
                f"{h.hitungan.get('panggilan_rekursif', 0)} | "
                f"pembatalan warna: "
                f"{h.hitungan.get('pembatalan_warna', 0)}"
            )
    if rincian:
        cetak_judul("PENETAPAN SLOT PER KEGIATAN", 69)
        print(
            f"{'ID':<5} {'Kode':<8} {'Greedy':>7} {'Backtracking':>12} "
            f"{'DSATUR':>8} Mata Kuliah"
        )
        print("-" * 69)
        for k in kegiatan:
            print(
                f"{k.id_kegiatan:<5} {k.kode_mk:<8} "
                f"{'S' + str(hasil['Greedy'].warna[k.id_kegiatan]):>7} "
                f"{'S' + str(hasil['Backtracking'].warna[k.id_kegiatan]):>12} "
                f"{'S' + str(hasil['DSATUR'].warna[k.id_kegiatan]):>8} "
                f"{k.mata_kuliah}"
            )
    return {
        "skenario": skenario, "jumlah_simpul": len(graf.simpul), "jumlah_sisi": len(graf.sisi),
        "batas_bawah": bawah,
        **{f"warna_{nama.lower()}": h.jumlah_warna for nama, h in hasil.items()},
        "status": "VALID",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Program perbandingan Greedy, Backtracking, DSATUR berbasis empat KRS")
    parser.add_argument("--data", type=Path, default=SOURCE, help="CSV sumber KRS")
    parser.add_argument("--skenario", choices=[*GROUPS, "gabungan", "semua"], default="semua",
                        help="A=2025 A, B=2025 B, C=2026 A, D=2026 B, gabungan, atau semua")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "hasil_program", help="Folder keluaran")
    parser.add_argument("--rincian", action="store_true", help="Cetak warna semua mata kuliah ke terminal")
    args = parser.parse_args()

    semua = baca_krs(args.data)
    cetak_judul("PEWARNAAN GRAF KRS")
    print(f"Berhasil memuat {len(semua)} entri KRS")
    print(f"Total SKS: {sum(item.sks for item in semua)}")
    print("Catatan: satu warna adalah slot abstrak, bukan jadwal atau ruangan nyata.")
    skenario = [*GROUPS, "gabungan"] if args.skenario == "semua" else [args.skenario]
    ringkasan = [analisis_skenario(k, semua, args.output_dir, args.rincian) for k in skenario]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    simpan_csv(args.output_dir / "ringkasan_perbandingan.csv", ringkasan,
               ["skenario", "jumlah_simpul", "jumlah_sisi", "batas_bawah",
                "warna_greedy", "warna_backtracking", "warna_dsatur", "status"])
    cetak_judul("RINGKASAN PERBANDINGAN")
    print(
        f"{'Skenario':<10} {'Simpul':>7} {'Sisi':>6} {'Batas':>7} "
        f"{'Greedy':>7} {'Backtracking':>13} {'DSATUR':>8} {'Status':>8}"
    )
    print("-" * 77)
    for r in ringkasan:
        print(
            f"{r['skenario'].upper():<10} {r['jumlah_simpul']:>7} "
            f"{r['jumlah_sisi']:>6} {r['batas_bawah']:>7} "
            f"{r['warna_greedy']:>7} {r['warna_backtracking']:>13} "
            f"{r['warna_dsatur']:>8} {r['status']:>8}"
        )
    cetak_judul("HASIL DISIMPAN")
    print(f"Folder: {args.output_dir.resolve()}")
    print("CSV  : slot, konflik, jejak, dan ringkasan")
    print("JSON : laporan, operasi, dan verifikasi")
    print("DOT  : grafik konflik untuk Graphviz")


if __name__ == "__main__":
    main()
