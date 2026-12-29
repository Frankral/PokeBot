/**
 * Serveur local uniquement : autorise le bot (invité) à écrire dans le chat des combats.
 * À copier dans pokemon-showdown/server/chat-plugins/ puis redémarrer Showdown.
 * Sans effet si le serveur n'est pas lancé avec --no-security.
 */
export const loginfilter: Chat.LoginFilter = user => {
	if (Config.noguestsecurity && user.id.startsWith('pokebot')) user.autoconfirmed = user.id;
};
