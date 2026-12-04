import sys,csv,re
files=[(6,"60b268fa",2013),(7,"fb83cabc",2013),(9,"cdab3323",2013),(10,"fe081e9f",2013),(11,"6f57f9e2",2013),(12,"fa825af1",2013),(1,"8feee599",2014)]
sp=["triglia_blanche","chourou","sardine"]
out=[]
def num(s):
    s=s.strip().replace(",",".")
    return float(s) if s else None
for mois,f,y0 in files:
    L=open(f"/mnt/user-data/uploads/{f}-attachment.txt",encoding="utf-8").read().splitlines()
    L=[x.rstrip("\r") for x in L]; i=next(k for k,l in enumerate(L) if "سماك" in l and "الإحصائية" in l)
    mode=None;data={}
    for l in L[i:]:
        s=re.sub(r"^\s*\d+\t","",l,count=1) if False else l
        if "Téléphone" in l: break
        if l.strip()=="الكميات": mode="q";continue
        if l.strip()=="الأسعار": mode="p";continue
        c=l.split("\t")
        c=[x for x in c]
        if len(c)>=10 and c[-1].strip().isdigit() and mode:
            c=c[-10:]; day=int(c[9])
            for k,e in enumerate(sp):
                for y,idx in ((y0,1),(y0+1,2)):
                    data.setdefault((y,day,e),{})[mode]=num(c[3*k+idx])
    for (y,d,e),v in data.items():
        if v.get("p") or v.get("q"):
            out.append([f"{y}-{mois:02d}-{d:02d}",y,mois,d,e,v.get("p"),v.get("q")])
out.sort(key=lambda r:(r[4],r[0]))
w=csv.writer(open("fish_daily_2013_2014.csv","w",encoding="utf-8-sig",newline=""))
w.writerow(["date","annee","mois","jour","espece","prix_millimes_kg","quantite_tonnes"]);w.writerows(out)
print(len(out))
import collections;print(collections.Counter((r[2],r[1]) for r in out))
