"""Vérification autonome du registre : python3 code/verify_chain.py outputs/ledger.json [hash_attendu_du_dernier_bloc]"""
import json
import sys

from blockchain import verify_chain

path = sys.argv[1] if len(sys.argv) > 1 else "outputs/ledger.json"
with open(path, encoding="utf-8") as f:
    d = json.load(f)
ok, msg = verify_chain(d["chain"], d["difficulty"])
if ok and len(sys.argv) > 2 and d["chain"][-1]["hash"] != sys.argv[2]:
    ok, msg = False, "le dernier bloc n'est pas celui attendu (blocs supprimés ou chaîne réécrite)"
print(("VALIDE : " if ok else "INVALIDE : ") + msg)
if ok:
    print("hash du dernier bloc :", d["chain"][-1]["hash"])
sys.exit(0 if ok else 1)
