/**
 * Serveur Render uniquement : dès qu'un joueur choisit son pseudo, son combat contre PokeBot commence.
 * Activé par Config.pokebotautobattle. Ne pas copier dans le Showdown d'entraînement.
 */
const MAX_BATTLES = 5;

function activeBattles(user: User) {
	return [...user.games].filter(roomid => {
		const battle = Rooms.get(roomid)?.battle;
		return battle && !battle.ended;
	}).length;
}

// Ouvre tout seul la fenêtre de pseudo d'un visiteur qui n'en a pas encore.
// Le client n'a que ce message pour l'ouvrir : il affiche « Someone is already using the name PokeBot ».
export const hostfilter: Chat.HostFilter = (host, user, connection) => {
	if (!Config.pokebotautobattle) return;
	// Délai pour laisser le client retrouver un pseudo déjà choisi (et le bot s'identifier)
	setTimeout(() => {
		if (!user.connected || user.named || !user.connections.includes(connection)) return;
		connection.send('|nametaken|PokeBot|Choisis ton pseudo pour combattre PokeBot.');
	}, 4000);
};

export const loginfilter: Chat.LoginFilter = user => {
	if (!Config.pokebotautobattle || !user.named || user.id.startsWith('pokebot')) return;
	// Laisse au client le temps de terminer sa connexion
	setTimeout(() => {
		const bot = Users.get('pokebot');
		if (!bot?.connected || !user.connected || !user.named) return;
		// Pas de second combat pour un joueur qui recharge la page
		if (activeBattles(user)) return;
		if (activeBattles(bot) >= MAX_BATTLES) {
			return user.popup("PokeBot joue déjà plusieurs combats. Défie-le dans quelques minutes.");
		}
		Rooms.createBattle({ format: 'gen9randombattle', players: [{ user }, { user: bot }], rated: false });
	}, 1500);
};
