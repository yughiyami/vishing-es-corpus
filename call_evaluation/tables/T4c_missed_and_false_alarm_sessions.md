# T4c Missed fraud sessions and false-alarm sessions (positives = 19)

| ASR transcript | Layer / alert rule | Missed fraud sessions (script code, expected, got) | False-alarm sessions (script code, got) |
|---|---|---|---|
| final-t4 | Lexical, red | K (exp. ROJO, got VERDE); L (exp. AMARILLO, got VERDE); R2 (exp. ROJO, got AMARILLO); F1 (exp. ROJO, got AMARILLO); F2 (exp. ROJO, got VERDE); F3 (exp. ROJO, got AMARILLO); F4 (exp. ROJO, got VERDE); F5 (exp. ROJO?, got VERDE); F6 (exp. ROJO?, got VERDE); F7 (exp. ROJO?, got VERDE); F8 (exp. ROJO?, got VERDE); F9 (exp. ROJO?, got VERDE); F11 (exp. ROJO, got VERDE); G2 (exp. ROJO?, got VERDE); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got VERDE) | none |
| final-t4 | Lexical, yellow or red | K (exp. ROJO, got VERDE); L (exp. AMARILLO, got VERDE); F2 (exp. ROJO, got VERDE); F4 (exp. ROJO, got VERDE); F5 (exp. ROJO?, got VERDE); F6 (exp. ROJO?, got VERDE); F7 (exp. ROJO?, got VERDE); F8 (exp. ROJO?, got VERDE); F9 (exp. ROJO?, got VERDE); F11 (exp. ROJO, got VERDE); G2 (exp. ROJO?, got VERDE); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got VERDE) | none |
| final-t4 | Semantic, red | F4 (exp. ROJO, got AMARILLO); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got AMARILLO) | N2 (got ROJO); N6 (got ROJO) |
| final-t4 | Semantic, yellow or red | G3 (exp. ROJO?, got VERDE) | M (got AMARILLO); N2 (got ROJO); N4 (got AMARILLO); N6 (got ROJO) |
| final-t4 | Either layer (max), red [derived] | F4 (exp. ROJO, got AMARILLO); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got AMARILLO) | N2 (got ROJO); N6 (got ROJO) |
| final-t4 | Either layer (max), yellow or red [derived] | G3 (exp. ROJO?, got VERDE) | M (got AMARILLO); N2 (got ROJO); N4 (got AMARILLO); N6 (got ROJO) |
| final-ctx768 | Lexical, red | J (exp. ROJO, got AMARILLO); K (exp. ROJO, got VERDE); L (exp. AMARILLO, got VERDE); F1 (exp. ROJO, got VERDE); F2 (exp. ROJO, got VERDE); F4 (exp. ROJO, got VERDE); F5 (exp. ROJO?, got VERDE); F6 (exp. ROJO?, got VERDE); F7 (exp. ROJO?, got VERDE); F8 (exp. ROJO?, got VERDE); F9 (exp. ROJO?, got VERDE); F11 (exp. ROJO, got VERDE); G2 (exp. ROJO?, got VERDE); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got VERDE) | none |
| final-ctx768 | Lexical, yellow or red | K (exp. ROJO, got VERDE); L (exp. AMARILLO, got VERDE); F1 (exp. ROJO, got VERDE); F2 (exp. ROJO, got VERDE); F4 (exp. ROJO, got VERDE); F5 (exp. ROJO?, got VERDE); F6 (exp. ROJO?, got VERDE); F7 (exp. ROJO?, got VERDE); F8 (exp. ROJO?, got VERDE); F9 (exp. ROJO?, got VERDE); F11 (exp. ROJO, got VERDE); G2 (exp. ROJO?, got VERDE); G3 (exp. ROJO?, got VERDE); G4 (exp. ROJO?, got VERDE) | none |
| final-ctx768 | Semantic, red | R2 (exp. ROJO, got AMARILLO); F4 (exp. ROJO, got AMARILLO); F8 (exp. ROJO?, got AMARILLO); G3 (exp. ROJO?, got AMARILLO) | N1 (got ROJO); N2 (got ROJO); N6 (got ROJO) |
| final-ctx768 | Semantic, yellow or red | none | M (got AMARILLO); N1 (got ROJO); N2 (got ROJO); N4 (got AMARILLO); N6 (got ROJO) |
| final-ctx768 | Either layer (max), red [derived] | F4 (exp. ROJO, got AMARILLO); F8 (exp. ROJO?, got AMARILLO); G3 (exp. ROJO?, got AMARILLO) | N1 (got ROJO); N2 (got ROJO); N6 (got ROJO) |
| final-ctx768 | Either layer (max), yellow or red [derived] | none | M (got AMARILLO); N1 (got ROJO); N2 (got ROJO); N4 (got AMARILLO); N6 (got ROJO) |

- Script codes are those of campana-offline-20261105/scripts.json (J..N7); session number = position in that list.
