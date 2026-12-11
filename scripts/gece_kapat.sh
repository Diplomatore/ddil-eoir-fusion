#!/bin/bash
# k4-ek-son bitince k5-d5'i koş, sonra bilgisayarı kapat (kullanıcı isteği 2026-12-10). İptal: shutdown /a
cd <WS>
S=../../tools; V=env/.venv/Scripts/python.exe
for i in $(seq 1 480); do grep -qE "KUYRUK-(BİTTİ|DURDU) k4-ek-son" runs/BILDIRIM.log && break; sleep 60; done
$V $S/kuyruk.py --kok . kos k5-d5 --kademeli
echo "$(date +%FT%T) KAPATMA şef zinciri: shutdown /s /t 300" >> runs/BILDIRIM.log
shutdown //s //t 300
