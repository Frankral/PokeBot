
// --- Réglages pour un serveur public sur Render (ajoutés à config-example.js) ---

// Les joueurs et le bot choisissent un pseudo sans compte
exports.noguestsecurity = true;

// Le combat contre PokeBot démarre dès que le joueur a choisi son pseudo
exports.pokebotautobattle = true;

// Aucun accès console : ni depuis une adresse IP, ni par les sockets REPL
exports.consoleips = [];
exports.repl = false;
exports.watchconfig = false;

// Tout dans un seul processus, pour tenir dans les 512 Mo gratuits
exports.subprocesses = 0;

// Render place un relais devant le serveur : lire la vraie adresse des joueurs
exports.proxyip = ['10.0.0.0/8', '100.64.0.0/10', '127.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'];
