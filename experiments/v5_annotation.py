"""Auditable trilingual semantic templates. Abstain when a clause is not supported."""
import html
import re

# Each pattern requires an explicit proposition or an idiomatic expression rather
# than transferring a candidate's search category. Negatives and ambiguous contexts
# are handled separately; these are weak references, not complete human labels.
RULES={
"en":{
"other_discipline":r"(?:nba|league|mavericks|dallas|team|bench|officials?).{0,80}(?:\bfined\b|\bfines\b|bench decorum fine|\bsuspended\b|\bsuspension\b).{0,45}(?:\$|for|\d|game|league|players?)|(?:\bfined\b|\bsuspended\b).{0,32}(?:for|\$|\d+ games?)",
"other_commemoration":r"(?:retir(?:e|es|ed|ing|ement).{0,45}(?:jersey|shirt|no\. 41|number 41)|(?:jersey|number 41|no\. 41).{0,40}retir|(?:unveil|built?|erect|design|will get|will have|deserves?).{0,38}statue|statue.{0,42}(?:honor|unveil|outside|arena|dirk)|inducted into.{0,18}hall of fame)",
"other_game_sim":r"(?:nba ?2k(?:2[0-9])?|2k22).{0,65}(?:rebuild|simulation|myleague|vs|gameplay|franchise|mycareer|season)|(?:myleague|simulate|video game|2k rebuild|playstation|xbox|nintendo switch).{0,65}(?:mavs|mavericks|nba ?2k|dallas)|(?:mavs|mavericks).{0,58}(?:nba ?2k(?:2[0-9])?|2k22)",
"other_identity":r"(?:national anthem|anthem).{0,45}(?:\bsing\b|sung|played|performance|policy|\bstop\b)|(?:sing|stop(?:ped)? playing|protest).{0,45}(?:national anthem|anthem)|(?:jersey|uniform|logo|city edition|court design).{0,35}(?:design|colorway|color scheme|unveil|retro|look(?:s)? great)|(?:redesign|unveil|reveal|redesigned).{0,45}(?:jersey|uniform|logo|court)",
"other_community":r"(?:donat(?:e[ds]?|ing|ion[s]?)|pledged|players volunteered|charity event|community event|scholarship).{0,55}(?:\$|foundation|school|children|community|dallas|mavs)|(?:filed a lawsuit|sued the|sex trafficking|security incident|lawsuit filed).{0,85}(?:mavericks|arena|\baac\b|cuban)",
"other_rule":r"(?:nba|league|basketball).{0,25}(?:bylaws|rule change|new rule|rulebook|protocol change)|(?:change|violat\w+|enforce).{0,26}(?:the league rules?|nba rules?)",
"transactions":r"(?:re[- ]?sign|waiv(?:e|ed|ing)|sign(?:ed|ing)?(?: him| \w+ to (?:a|an)| a (?:\d|two|three|four|five|multi|new|contract))|trad(?:e|es|ed|ing) (?:for|away|\w+ to|\w+ for)|(?:trade|traded|swap).{1,20}(?:porzingis|brunson|dinwiddie|luka|a pick|a center)|(?:free agen(?:t|cy)|buyout|contract extension).{0,45}(?:\bwill\b|summer|agree|offered|became|sign|\$|market)|(?:signed|signing|waiving|drafted|drafting|landed).{0,35}(?:with dallas|with the mavericks|mavs|mavericks|\bpick\b|a deal|contract|picks|to dallas)|(?:keep|retain|let).{0,16}(?:brunson|luka|porzingis|finney.smith|dinwiddie).{0,35}(?:walk|free agen|summer|contract|\bpay\b)|(?:mavs|mavericks|dallas).{0,36}(?:waiv\w+|re-sign\w*|acquir\w+|trad(?:e|ed|es|ing)\b|release(?:d|s)?|\bcut ties\b)|(?:dallas|mavs) (?:gets?|receive[sd]?).{0,54}(?:picks?|wizards|nets|in exchange)|\b(?:pick \d+|\d+(?:st|nd|rd|th) pick)\b.{0,25}\bdraft\b|(?:send|sent).{1,25}(?:a first|a second|picks? to|in exchange)|(?:bring|want).{0,25}(?:to dallas|to the mavs|to the mavericks))",
"injury":r"(?:injury report|ruled out|questionable for|out tonight|out tomorrow|won.t play|will miss|not playing tonight|left (?:the )?game|underwent surgery|health and safety protocols|questionable with)",
"team":r"(?:the|this|our|mavs|dallas) team.{0,40}(?:defens|offens|weak|strong|better|worst|best|roster|season)|(?:rotation|lineup|starting five).{0,35}(?:adjust|change|use|better|bad|start|should|bench|looks|tonight|vs\b)|(?:coach(?:ing)?|kidd).{0,32}(?:tactics?|adjustments?|should bench|should start|rotations?|is (?:a|the) (?:great|bad|best)|coaching well)|(?:start|bench|sit|play).{1,32}(?:instead of|more minutes|less minutes|in the lineup)|(?:this season|all season|over the season|regular season).{0,35}(?:defense|offense|record|best team|worst team|team strength)|(?:dallas|mavericks|mavs).{0,25}(?:need better defense|are the best team|need to defend|best team in|are a contender|not a contender)",
"player":r"(?:\d+\s*(?:pts|points)\b.{0,45}\d+\s*(?:reb|assists)|(?:luka|brunson|dirk|porzingis|dinwiddie|curry|booker|bullock).{0,30}(?:scored|dropped|carried|shot|is (?:so |the )?(?:good|bad|great|washed|better|best|goat)|\d+ pts|triple.double|deserves mvp|played (?:well|badly))|triple.double|finals mvp|rookie of the year|all.star selection|career.high)",
"game":r"(?:\b\d{2,3}\s*[-–:]\s*\d{2,3}\b|quarter|halftime|game [1-7]|overtime|buzzer|tipoff|final score|beat (?:the |utah|dallas)|(?:mavs|mavericks|dallas|utah).{0,20}(?:win|won|lose|lost|lead).{0,24}(?:game|tonight|today|\d|series|\bby\b)|(?:game|matchup).{0,30}(?:tonight|tomorrow|yesterday|vs\b)|(?:mavs|mavericks|dallas).{0,22}\bvs\b|series.{0,14}\b[0-4][-–][0-4]\b|(?:win|lose) (?:in [4567]|tonight))",
"fan":r"\b(?:let.?s go mavs|go mavs|go dallas|love (?:my|the) mavs|proud of (?:my |the )?(?:mavs|mavericks)|mavs fan(?:s)?|fan since|season tickets?|buy(?:ing)? tickets?|tickets? (?:were|are|for|cost)|(?:watch|watching) (?:the |this )?game|watching from|broadcast (?:is|was|kept|sucks)|arena atmosphere|crowd (?:is|was)|league pass|watch party|no broadcast|on (?:espn|tnt|nba tv))\b",
"language":r""
},
"es":{
"other_discipline":r"(?:nba|liga|mavericks|dallas).{0,65}(?:mult[óaó]|sancion[óaó]|suspendi[ódó]|suspensión).{0,34}(?:por|dólar|\$|vez|de \d|partidos?)|(?:multa|sanción).{0,30}(?:de \d|por conducta|por el banquillo|del banquillo)",
"other_commemoration":r"(?:retir\w*|colgar\w*).{0,45}(?:camiseta|dorsal|número 41)|(?:camiseta|dorsal|número 41).{0,38}retir|(?:inaugur\w*|estatua|levant\w*).{0,36}(?:honor|nowitzki|homenaje)|(?:homenaj\w*|salón de la fama).{0,38}(?:dirk|nowitzki|jugador)",
"other_game_sim":r"(?:nba ?2k(?:2[0-9])?|2k22).{0,50}(?:partido|temporada|mavs|dallas|reconstru|liga virtual)|(?:dallas|mavericks|mavs).{0,60}(?:nba ?2k(?:2[0-9])?|2k22)|(?:liga virtual|videojuego|simulaci[oó]n).{0,60}(?:nba|mavs|mavericks)",
"other_identity":r"(?:himno|uniforme|logotipo|camiseta city edition).{0,32}(?:nacional|diseño|diseñ|present|nuev|retir|rediseñ)|(?:presenta|diseñ|cant\w*|toc\w*).{0,25}(?:el himno|uniforme|logotipo|camiseta city)",
"other_community":r"(?:donaci[oó]n|donó|beca|fundación|benéfic|demanda judicial|arrestados).{0,75}(?:mavericks|dallas|estadio|niños|escuela)|(?:mavericks|dallas).{0,50}(?:donó|beca|fundación|benéfic)",
"other_rule":r"(?:nba|liga).{0,22}(?:cambio de regla|reglamento|nueva regla)|(?:cambia|infringi).{0,25}(?:reglamento|reglas? de la nba)",
"transactions":r"(?:traspas\w*|fich\w*|renov\w*|intercambi\w*).{0,40}(?:por|con|a |contrato|dallas|mavericks|mavs|jugador|\bpick\b|millones)|(?:dallas|mavericks|mavs).{0,35}(?:traspas\w*|fich\w*|renov\w*|garantiza el contrato|cortan a)|(?:firm\w*|garantiza\w*|expir\w*).{0,26}(?:contrato|por \d|millones|dos años|diez días)|(?:agente libre|buyout).{0,30}(?:verano|mercado|renovar|dallas|mavs)|(?:se une|llega|regresa|se marcha|se queda).{0,26}(?:a dallas|a los mavericks|otra franquicia)|(?:seleccion\w*|elig\w*).{0,30}(?:draft|\bpick\b)",
"injury":r"(?:lesionad\w*|lesión|es duda|no jugará|será baja|baja confirmada|protocolo de salud|molestias)",
"team":r"(?:quinteto titular|rotación).{0,35}(?:vs|ante|cambi|mejor|jugad|titular|partido)|(?:táctica|estrategia|entrenador|kidd).{0,32}(?:ajuste|dirige|gran|malo|rotación|defens|mejor)|(?:dallas|mavericks).{0,35}(?:defiende mejor|equipo contendiente|mejor equipo|mala temporada|gran temporada)|(?:temporada|rendimiento colectivo).{0,36}(?:brillante|irregular|buena|mala|defens|ofens)|(?:saca|mete|deja).{0,20}(?:banquillo|titular|quinteto)",
"player":r"(?:\d+ puntos.{0,34}\d+ (?:rebotes|asistencias)|(?:luka|brunson|doncic|nowitzki|porzingis|curry|dinwiddie).{0,35}(?:anotó|dominó|lideró|es (?:el )?(?:mejor|peor|bueno|malo|genial)|triple.doble|mvp|\d+ puntos|es un crack))|(?:triple.doble|máximo anotador|mvp de|novato del año)",
"game":r"(?:\b\d{2,3}\s*[-–:]\s*\d{2,3}\b|(?:primer|segundo|tercer|último) cuarto|al descanso|tiempo extra|(?:venció|vencen|derrotó|ganó|ganan|perdió|pierde|paliza|remontó).{0,32}(?:ante|contra|a los|hoy|anoche|dallas|mavericks|por\b)|(?:partido|encuentro|duelo).{0,34}(?:de hoy|de anoche|ante|contra|ganad\w+|esta noche)|(?:serie|eliminatoria).{0,22}(?:igual|\d-\d|remont|victoria))",
"fan":r"\b(?:vamos mavs|vamos dallas|los amo|los quiero|soy (?:fan|hincha)|afición|hinchada|transmisi[oó]n|retransmisi[oó]n|entradas? (?:para|caras|car[oa]s|al)|voy a ver|ver en vivo|en league pass|ambiente (?:en|del))\b",
"language":r""
},
"pt":{
"other_discipline":r"(?:nba|liga|mavericks|dallas).{0,60}(?:multa|multad|puniç|suspens).{0,35}(?:por|dól|\$|vez|de \d|jogos?)|(?:multa|multad\w+|suspens\w+).{0,40}(?:por|\$|\d+ mil|conduta|decoro)",
"other_commemoration":r"(?:(?:aposent\w*|pendur\w*).{0,45}(?:camisa|número 41)|(?:camisa|número 41).{0,40}aposent|(?:estátua|homenagem).{0,35}(?:dirk|nowitzki|honra)|(?:ergu\w*|inaugur\w*|far[áa]).{0,40}estátua|(?:hall da fama).{0,30}(?:dirk|nowitzki))",
"other_game_sim":r"(?:nba ?2k(?:2[0-9])?|2k22).{0,65}(?:jogo|jogando|dallas|mavs|temporada|simula|nba virtual)|(?:dallas|mavs|mavericks).{0,70}(?:nba ?2k(?:2[0-9])?|2k22)|(?:simulação|videogame).{0,48}(?:dallas|nba|mavs)",
"other_identity":r"(?:hino|uniforme|logotipo|camisa city edition).{0,40}(?:nacional|desenh|design|versa|história|nov\w*|apresenta)|(?:cant\w*|toc\w*|apresent\w*).{0,22}(?:o hino|o uniforme|o logotipo|a camisa city)",
"other_community":r"(?:doaç|doou|beneficente|fundação|bolsa de estudos|processo judicial|processou).{0,68}(?:mavericks|dallas|arena|crianças|escola)|(?:mavericks|dallas).{0,55}(?:doou|caridade|fundação|beneficente)",
"other_rule":r"(?:nba|liga).{0,24}(?:regulamento|mudança de regra|nova regra)|(?:mud\w+|viola\w+|revis\w+).{0,18}(?:regulamento|regras? da nba)",
"transactions":r"(?:troc\w+|negoci\w+|renov\w+|dispens\w+).{0,38}(?:contrato|por|para (?:o |a )?|com|mavericks|dallas|mavs|porzingis|picks?|jogador|milhões)|(?:mavs|mavericks|dallas).{0,40}(?:está trocando|fez a troca|faz.{0,9}troca|renova|dispensa|assinou|acerta a contratação)|(?:assin\w*|expir\w*).{0,32}(?:contrato|com (?:os |o )?(?:dallas|mavericks)|milhões|dez dias|por \d)|(?:agente livre|free agency).{0,35}(?:verão|mercado|dallas|mavs|renova)|(?:foi escolhido|escolhe\w*|selecion\w*).{0,30}(?:escolha|draft|picks?)|(?:chega|chegou|vai|volta|saiu).{0,12}(?:para (?:o |os )?(?:dallas|mavericks)|do dallas).{0,29}(?:contrato|reforço|troca)|(?:dallas|mavs).{0,28}(?:deve manter|tem de manter|precisa contratar|precisa renovar)",
"injury":r"(?:lesão|lesionad\w*|desfalque|fora do jogo|não joga|não vai jogar|questionável|protocolo de saúde|não treinou|vai perder o jogo|machucad\w*)",
"team":r"(?:tática|rotação|quinteto titular|defesa coletiva|ajustes).{0,36}(?:trocas rápidas|dobras?|dallas|kidd|melhor|pior|defens|treinador|jogo|titular)|(?:kidd|treinador).{0,35}(?:treinando|mudou|ajuste|taticamente|ótimo|péssimo|rotação)|(?:dallas|mavericks).{0,35}(?:melhor defesa|time forte|equipe forte|pior defesa|melhor time|melhor temporada|contender)|(?:temporada|franquia).{0,30}(?:brilhante|boa|péssima|defensiva|regularidade)|(?:banco|titular).{0,27}(?:deveria|rotação|prefiro|tirar|colocar)",
"player":r"(?:\d+ pontos.{0,35}\d+ (?:rebotes|assistências|ressaltos)|(?:luka|doncic|dončić|brunson|nowitzki|porzingis|curry|dinwiddie).{0,35}(?:marcou|anotou|fez \d|carregou|dominou|jogou muit|é (?:o )?(?:melhor|pior|gênio|craque)|\d+ pts|mvp|triplo.duplo))|(?:triplo.duplo|triple.double|mvp das finais|recorde de pontos)",
"game":r"(?:\b\d{2,3}\s*[-–:]\s*\d{2,3}\b|(?:primeiro|segundo|terceiro|último) quarto|fim do quarto|prorrogação|(?:venceu|derrotou|ganhou|perdeu|amassou|bateu|virada).{0,35}(?:dallas|mavs|mavericks|utah|jazz|hoje|ontem|por|fora de casa|casa)|(?:jogo|duelo|partida|confronto).{0,28}(?:hoje|amanhã|ontem|contra|entre|vs|das finais)|(?:dallas|mavericks|mavs).{0,22}(?:contra|\bx\b|\bvs\b)|(?:série|playoffs).{0,18}\b[0-4][-–][0-4]\b)",
"fan":r"\b(?:vamos mavs|vamos dallas|vai mavs|sou (?:torcedor|fã)|torc\w+ pelo|torcida|ingressos?|assistindo|assistir ao jogo|passa na tv|transmissão|na espn|na band|league pass|clima na arena|sem transmissão)\b",
"language":r""
}}
RULES={l:{k:re.compile(v,re.I) for k,v in rr.items() if v} for l,rr in RULES.items()}
SPAM=re.compile(r"free bet|bonus code|promo code|discount code|buy now|on sale now|bookmaker|odds:.{0,12}(?:stake|bet)|\bodd:.{0,12}(?:betano|bet365)|\bvalor investido\b|apuesta gratis|afiliaci[oó]nvip|apuesta en vivo|c[oó]digo promocional|clique e ganhe|use meu cupom|\bget \$\d+ in bitcoin\b|nft (?:sale|release|drop)|limited edition release|tix as low as|live hd.{0,70}retweet|retweet.{0,40}to support us",re.I)
VIRTUAL=re.compile(r"nba ?2k(?:2[0-9])?|myleague|mycareer|videogame|videojuego",re.I)


def annotate(text, lang):
    clean=html.unescape(text)
    clean=re.sub(r"https?://\S+"," ",clean)
    # Preserve handles as readable tokens for subject mentions while removing punctuation.
    clean=re.sub(r"@(?:dallasmavs|mavspr)\b"," Dallas Mavericks ",clean,flags=re.I)
    clean=re.sub(r"@(?:luka7doncic|swish41|jalenbrunson1|kporzee|sdinwiddie_25)\b",
                 lambda m: " "+{"luka7doncic":"Luka","swish41":"Dirk","jalenbrunson1":"Brunson",
                                "kporzee":"Porzingis","sdinwiddie_25":"Dinwiddie"}[m.group()[1:].lower()]+" ",
                 clean,flags=re.I)
    clean=re.sub(r"@\w+"," ",clean)
    clean=clean.replace("#"," ")
    clean=" ".join(clean.split())
    spam=SPAM.search(clean)
    if spam:
        return "X","promotional proposition",spam.group()
    tests={key:rx.search(clean) for key,rx in RULES[lang].items()}
    hit={k:m.group() for k,m in tests.items() if m}
    if not hit:
        return "U","no explicit V3 proposition from semantic templates",""
    if re.search(r"(?:scooby doo|it.s a lie|click here to claim)",clean,re.I):
        return "U","explicit parody or unverifiable promotional context",clean
    virtual=VIRTUAL.search(clean)
    other=[k for k in hit if k.startswith("other_")]
    codes=set()
    evidence={}
    if other:
        codes.add("O")
        evidence.update({k:hit[k] for k in other})
    if "transactions" in hit and not virtual:
        codes.add("R");evidence["transactions"]=hit["transactions"]
    for topic,key in [("P","player"),("T","team"),("G","game"),("F","fan")]:
        if key in hit and (not virtual or key=="fan" and "other_game_sim" not in hit):
            codes.add(topic);evidence[key]=hit[key]
    if lang=="pt" and not virtual and re.search(r"(?:gameday|dia de mavs|subiu a bola|enfrenta|enfrentar)",clean,re.I) and re.search(r"(?:dallas|mavs|mavericks)",clean,re.I):
        codes.add("G");evidence["game_schedule"]="stated game schedule or tipoff"
    if "injury" in hit and not virtual:
        codes.add("P");evidence["availability_not_transaction"]=hit["injury"]
    if not codes:
        return "U","ambiguous simulation or context",str(hit)
    return "".join(key for key in "PTRGFO" if key in codes),";".join(evidence)," | ".join(evidence.values())
