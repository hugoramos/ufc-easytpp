# BRACIS 2026: roteiro de fala (12 min + 3 min de perguntas)

Meta: 12:00 no total. Os 12 slides de conteúdo levam cerca de 55 s cada. Os slides de título e de agradecimento são curtos.
Estude o texto, não leia na hora. Se esquecer as palavras, fale a **frase-chave** do slide e siga em frente.

Os slides estão em inglês. Ao falar em português, os termos técnicos podem continuar em inglês, como aparecem na tela (score, kernel, embedding, softmax, *train short, test long*).

| # | Slide | Tempo | Acumulado |
|---|-------|-------|-----------|
| 1 | Título | 0:15 | 0:15 |
| 2 | Motivação: treinar curto, testar longo | 0:55 | 1:10 |
| 3 | Fundamentação: processo de Hawkes | 1:00 | 2:10 |
| 4 | Do THP ao RoTHP | 0:55 | 3:05 |
| 5 | O problema: o RoTHP oscila | 0:55 | 4:00 |
| 6 | Do trigonométrico ao hiperbólico | 0:55 | 4:55 |
| 7 | Decaimento com theta linha | 1:00 | 5:55 |
| 8 | Por que o decaimento é garantido (figura) | 1:00 | 6:55 |
| 9 | Configuração experimental | 0:55 | 7:50 |
| 10 | Tabela de resultados (L = 50) | 1:05 | 8:55 |
| 11 | NLL vs. comprimento do teste | 0:45 | 9:40 |
| 12 | Heatmap com todas as combinações | 0:55 | 10:35 |
| 13 | Conclusão | 1:00 | 11:35 |
| 14 | Obrigado | 0:10 | 11:45 |

Cerca de 15 s de folga para pausas e troca de slides.

---

## 1. Título (0:15)
Bom dia. Eu sou Hugo Ramos Soares, da Universidade Federal do Ceará. Este é um trabalho conjunto com César Lincoln Mattos e João Paulo Gomes. Vou apresentar o HoTHP, um Transformer Hawkes Process voltado para extrapolação de comprimento.

## 2. Motivação: treinar curto, testar longo (0:55)
**Frase-chave:** queremos treinar em sequências curtas e continuar confiáveis em sequências muito mais longas.

Sequências de eventos estão em todo lugar: mensagens em redes sociais, atendimentos em registros de saúde, alertas de telemetria, falhas em manutenção predial. E essas sequências estão ficando cada vez mais longas. O problema é que o Transformer tem custo quadrático no comprimento da sequência, então treinar em sequências muito longas é caro. Em modelos de linguagem, esse problema tem nome: *train short, test long*. A gente treina em sequências curtas, como à esquerda da figura, e depois usa o modelo em sequências bem mais longas, à direita. Seguindo o ALiBi, dizemos que um modelo extrapola quando o desempenho se mantém estável à medida que o comprimento do teste cresce em relação ao do treino. Aqui, desempenho é a log-verossimilhança. Em processos pontuais temporais, ainda não existe um modelo consolidado que faça isso bem.

## 3. Fundamentação: o processo de Hawkes (1:00)
**Frase-chave:** no processo de Hawkes, a influência de um evento passado decai exponencialmente.

Um processo pontual temporal descreve eventos em tempo contínuo. Ele é descrito pela intensidade condicional, lambda, que é a taxa instantânea de eventos dado o histórico. No processo de Hawkes, cada evento passado excita eventos futuros. A intensidade é uma taxa base, mi, mais uma soma de contribuições dos eventos passados. O kernel mais comum é o exponencial: alfa vezes e elevado a menos beta delta t. Dá para ver na figura: cada evento causa um salto na intensidade, e depois esse salto decai de volta para a taxa base. Essa é a ideia central desta apresentação: a influência de um evento passado decai exponencialmente com o tempo. Para treinar esses modelos, maximizamos a log-verossimilhança, e nos resultados vou mostrar a log-verossimilhança negativa, a NLL. Então, quanto menor, melhor.

## 4. Do THP ao RoTHP (0:55)
**Frase-chave:** o RoTHP é invariante no tempo, mas seno e cosseno oscilam.

O Transformer Hawkes Process, o THP, trouxe a autoatenção para processos pontuais. Ele soma ao embedding uma codificação senoidal do tempo absoluto de cada evento. O problema é que ele depende do tempo absoluto: se deslocarmos todos os instantes por uma constante, as predições mudam. O RoTHP resolve isso. Ele adapta o RoPE, o rotary position embedding, para tempo contínuo. A query e a key são rotacionadas por matrizes de rotação 2 por 2, e no produto interno as duas rotações se combinam em uma única rotação pela diferença de tempo. Então o score de atenção depende só de delta t, e o modelo é invariante no tempo. Essa é a parte boa. A parte ruim é que seno e cosseno oscilam, então o score não tem viés de recência.

## 5. O problema: a atenção do RoTHP oscila (0:55)
**Frase-chave:** um evento distante pode receber mais atenção do que um recente.

Aqui comparamos o perfil de atenção de cada modelo com o kernel de Hawkes verdadeiro, a linha tracejada. O kernel de Hawkes decresce de forma monotônica: eventos mais antigos sempre importam menos. A linha azul, o RoTHP, sobe e desce. Isso quer dizer que um evento distante pode receber um score maior do que um evento recente, só por causa da fase da oscilação. E isso piora quando extrapolamos. Em sequências mais longas, as diferenças de tempo chegam a valores que o modelo nunca viu no treino, e nessa região a fase é praticamente arbitrária. Então o que queremos são duas propriedades juntas: a invariância no tempo do RoTHP e um viés de decaimento exponencial, alinhado com o próprio processo de Hawkes. A linha vermelha, o HoTHP, é o que propomos.

## 6. Da rotação trigonométrica à hiperbólica (0:55)
**Frase-chave:** cosh e sinh não oscilam, mas crescem.

A nossa ideia vem do HoPE, um trabalho recente de modelos de linguagem. Mantemos a mesma estrutura de blocos, mas trocamos a rotação trigonométrica por uma hiperbólica: o cosseno vira cosseno hiperbólico, e o seno vira seno hiperbólico. A figura mostra a diferença para uma única frequência. A curva azul, o cosseno, oscila. As funções hiperbólicas são monotônicas, então a oscilação desaparece. Mas aparece outro problema: cosh e sinh crescem com a diferença de tempo. Se usássemos essas funções diretamente, o score cresceria com a distância, e os eventos distantes dominariam, o contrário do que queremos. Então precisamos de um jeito de controlar esse crescimento, e é isso que mostro no próximo slide.

## 7. Decaimento garantido com um theta linha aprendível (1:00)
**Frase-chave:** por construção, theta linha é sempre maior do que todos os thetas.

Seguindo o HoPE, multiplicamos o score por um fator de amortecimento, e elevado a menos delta t vezes theta linha, onde theta linha é um parâmetro aprendível. Se expandirmos o score para um par de dimensões, temos uma parte com cosh e uma parte com sinh, as duas multiplicadas pelo fator de amortecimento. A condição importante é esta: theta linha tem que ser maior do que a maior frequência theta. Aí o amortecimento vence o crescimento hiperbólico, e o score vai a zero exponencialmente à medida que a diferença de tempo cresce. Como theta linha é aprendido, não dá para simplesmente fixar o valor, então colocamos a restrição dentro da parametrização: theta linha é um softplus, mais o maior theta, mais um epsilon pequeno. O otimizador pode mover esse parâmetro à vontade, mas nunca consegue quebrar a restrição. E como o decaimento faz parte do kernel, ele vale para qualquer diferença de tempo.

## 8. Por que o decaimento é garantido (1:00)
**Frase-chave:** o amortecimento vence o crescimento, desde que theta linha seja maior que theta.

Vou mostrar isso visualmente, com uma única frequência. À esquerda estão os dois ingredientes: o cosh, em azul, cresce sem limite, e o fator de amortecimento, em verde, cai para zero. A pergunta é: quem vence quando multiplicamos os dois? À direita está a resposta. A linha vermelha é o produto com a nossa restrição, theta linha maior que theta: o amortecimento vence e o produto vai a zero. A linha tracejada mostra o que acontece se a restrição for violada, com theta linha menor que theta: o produto cresce, e eventos distantes passariam a dominar. Como a nossa parametrização garante theta linha maior que todos os thetas, isso vale para qualquer diferença de tempo, inclusive as que o modelo nunca viu no treino. O resto do modelo segue o THP, e o tempo entra apenas por esse kernel.

## 9. Configuração experimental (0:55)
**Frase-chave:** mesmo framework, mesmos dados, só o kernel de atenção muda.

Para testar, usamos dados sintéticos gerados por processos de Hawkes multivariados com dois tipos de evento, então conhecemos o processo verdadeiro. Usamos dois regimes. No decaimento lento, beta é 0,02, então eventos distantes ainda importam. No decaimento rápido, beta é 0,5, então só os eventos recentes importam. Em cada caso, temos 500 sequências de treino, 150 de validação e 200 de teste. Treinamos em sequências curtas, de 10 a 100 eventos, e testamos em sequências 2, 5 e 10 vezes mais longas, ou seja, até 1.000 eventos. A comparação é controlada: o HoTHP e o RoTHP estão implementados no EasyTPP, e a única diferença é o kernel de atenção. Usamos 5 sementes e o teste de Wilcoxon pareado, unilateral.

## 10. Tabela de resultados, L = 50 (1:05)
**Frase-chave:** no decaimento rápido, o HoTHP fica estável enquanto o RoTHP piora.

Esta tabela é para comprimento de treino 50. Olhem primeiro as linhas do decaimento rápido. O RoTHP começa em 1,68 e sobe até 2,25 em 10 vezes o comprimento do treino. O HoTHP fica em 1,69 em todas as colunas: praticamente plano. Em 10 vezes, a diferença é de 0,55 nats, e é estatisticamente significativa. Agora olhem os desvios padrão. Em 10 vezes, o RoTHP tem 0,25, e o HoTHP tem 0,01. Então o HoTHP não é só melhor na média, ele também é muito mais estável entre as sementes. No decaimento lento, o HoTHP também é melhor em todas as escalas de extrapolação, mas as margens são menores e não são significativas para esse comprimento de treino. Uma observação honesta: na primeira coluna, sem extrapolação, o RoTHP é um pouco melhor, por cerca de 0,01. A vantagem aparece justamente quando extrapolamos.

## 11. NLL à medida que o teste cresce (0:45)
**Frase-chave:** a linha azul sobe, a linha vermelha fica plana.

Este é o mesmo resultado em forma de gráfico. No eixo horizontal, o fator de extrapolação. No eixo vertical, a log-verossimilhança negativa. No decaimento rápido, à esquerda, a linha azul, o RoTHP, sobe rápido à medida que as sequências de teste ficam mais longas, e as barras de erro ficam mais largas. A linha vermelha, o HoTHP, fica plana, perto do valor que tem dentro da distribuição de treino. No decaimento lento, à direita, vemos o mesmo padrão, mas com uma diferença menor.

## 12. Vantagem do HoTHP em todas as combinações (0:55)
**Frase-chave:** quanto mais curto o treino e mais longo o teste, maior o ganho.

Agora todas as combinações juntas. Cada célula é a NLL do RoTHP menos a NLL do HoTHP, então verde quer dizer que o HoTHP é melhor. As linhas são os comprimentos de treino, e as colunas são os fatores de extrapolação. No decaimento rápido, à esquerda, todas as células são verdes e significativas: 12 de 12. E vejam o padrão: a célula mais escura fica no canto superior direito, com o treino mais curto, 10 eventos, e a extrapolação mais longa, 10 vezes. Ali o ganho passa de 1,5 nats. Ou seja, quanto menos dados o modelo vê no treino, mais o viés de decaimento ajuda. No decaimento lento, à direita, os ganhos são menores, mas 9 de 12 ainda são significativos. Então o benefício não se limita a processos rápidos.

## 13. Conclusão (1:00)
**Frase-chave:** o score de atenção decai exponencialmente, com a mesma forma do kernel de Hawkes.

Para concluir. Propusemos o HoTHP, que troca o kernel trigonométrico do RoTHP por um kernel hiperbólico com um decaimento aprendível, theta linha, sempre maior do que todas as frequências. Com isso, o score de atenção decai exponencialmente, com a mesma forma do kernel de Hawkes. Isso não é por acaso: é o viés indutivo que motiva o modelo. O HoTHP também mantém a invariância no tempo do RoTHP. No cenário de treinar curto e testar longo, ele tem uma log-verossimilhança estável, menor variância entre sementes e melhor alinhamento com o kernel verdadeiro. A principal limitação é que avaliamos apenas dados sintéticos. Isso nos deu controle sobre o processo gerador, mas dados reais podem ser mais complexos. Então o próximo passo são dados do mundo real, como transações financeiras, redes sociais e dados sísmicos.

## 14. Obrigado (0:10)
Muito obrigado pela atenção. Fico à disposição para perguntas.

---

## Perguntas prováveis (respostas curtas)
- **Por que só dados sintéticos?** Para controlar o processo gerador e isolar o efeito do kernel posicional. Dados reais ficam para trabalhos futuros.
- **Por que o RoTHP é melhor em 1x?** Ali não há extrapolação, então os dois modelos se ajustam ao regime de treino, e a diferença é pequena (0,008 nats no decaimento lento, 0,015 nats no rápido).
- **A ideia de extrapolar comprimento não é anterior ao ALiBi? O próprio Transformer já falava disso.** Sim, a ideia é anterior. O paper do Transformer escolheu a codificação senoidal justamente pela esperança de que ela extrapolasse para sequências mais longas. Mas foi só uma hipótese, que eles não testaram. O ALiBi foi quem testou isso de forma sistemática e mostrou que a codificação senoidal, na prática, extrapola muito pouco: a perplexidade piora logo depois do comprimento de treino. Foi ali que surgiram o protocolo *train short, test long* e a definição de extrapolação que a gente adapta. Por isso citamos o ALiBi. (Opcional: "E isso importa para TPPs, porque o THP usa essa mesma codificação senoidal, só que no tempo absoluto. O RoTHP troca por rotação, e o nosso trabalho mostra que a rotação também não basta: falta o viés de decaimento.") Não cite números da dissertação aqui: o paper só compara RoTHP e HoTHP.
- **E o ALiBi?** O ALiBi decai linearmente, o que não combina com o kernel exponencial de Hawkes (slide de backup com os perfis de atenção).
- **Por que o decaimento lento não é significativo para L = 50?** No decaimento lento, as diferenças de tempo relevantes são menores, então a oscilação do RoTHP atrapalha menos. p = 0,062 em 10x.
- **Dá overflow?** Não. Cosh e sinh são combinados com o fator de amortecimento e, como theta linha é maior que o maior theta, todos os expoentes são negativos.
- **O peso de atenção dos eventos distantes vai a zero?** Não exatamente. O que vai a zero é o score, antes do softmax. Então os eventos distantes ficam com um score neutro, perto de zero, que não depende mais do conteúdo deles. Só os eventos recentes conseguem se destacar, para cima ou para baixo. Esse é o viés de recência.
- **O score do HoTHP é monotônico?** Não necessariamente, porque os coeficientes vêm de q e k e podem ter qualquer sinal (o termo com sinh, por exemplo, começa em zero e sobe um pouco antes de decair). O que garantimos é que o score vai a zero exponencialmente para qualquer delta t, e que ele não oscila indefinidamente como o RoTHP. Quando q e k estão alinhados, como nas figuras, aí sim é monotônico.
- **E o termo com sinh? O slide só mostra o cosh.** O sinh amortecido também vai a zero, com a mesma taxa: para delta t grande, cosh e sinh ficam praticamente iguais. Ele só começa em zero em vez de um. Mostramos o cosh para deixar a figura simples.
- **As sequências têm exatamente L eventos?** No máximo L. O simulador para em L eventos ou em um horizonte de tempo. No decaimento lento, as sequências curtas ficam um pouco abaixo do alvo (por exemplo, cerca de 7 eventos para L = 10), porque o processo começa com intensidade baixa.
- **Detalhes da arquitetura?** Slide de backup com a arquitetura completa (normalização, sem tempo no embedding, camada de intensidade).
- **Resultados por comprimento de treino?** Slides de backup com a NLL por comprimento de treino.
