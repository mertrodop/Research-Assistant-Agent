"""The evidence ledger: every card the researcher saw (candidates) and kept (per section)."""

from __future__ import annotations

from writer.schema import EvidenceCard, EvidenceKind


class Ledger:
    def __init__(self) -> None:
        self.cards: dict[str, EvidenceCard] = {}
        self._by_key: dict[tuple[str, str, str, str], str] = {}

    def propose(
        self,
        kind: EvidenceKind,
        source: str,
        locator: str,
        quote: str,
        cite_key: str | None = None,
        fields: dict[str, str] | None = None,
    ) -> EvidenceCard:
        """Register a card; the same (kind, source, locator, quote) gets the same id."""
        key = (kind, source, locator, quote)
        if key in self._by_key:
            return self.cards[self._by_key[key]]
        card = EvidenceCard(id=f"E{len(self.cards) + 1}", kind=kind, source=source,
                            locator=locator, quote=quote, cite_key=cite_key,
                            fields=dict(fields or {}))
        self.cards[card.id] = card
        self._by_key[key] = card.id
        return card

    def get(self, card_id: str) -> EvidenceCard | None:
        return self.cards.get(card_id.strip())

    def cite_keys(self) -> set[str]:
        return {c.cite_key for c in self.cards.values() if c.cite_key}
