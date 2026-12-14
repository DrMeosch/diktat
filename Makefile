PREFIX   ?= /usr/local
DESTDIR  ?=
FEATURES ?=
CARGO    ?= cargo

CARGO_FLAGS := --release --locked $(if $(FEATURES),--features $(FEATURES),)

.PHONY: build test lint install uninstall clean

build:
	$(CARGO) build $(CARGO_FLAGS)

test:
	$(CARGO) test --locked $(if $(FEATURES),--features $(FEATURES),)

lint:
	$(CARGO) fmt --check
	$(CARGO) clippy --all-targets --locked -- -D warnings

install:
	install -Dm755 target/release/diktat $(DESTDIR)$(PREFIX)/bin/diktat
	install -Dm644 contrib/diktat.service $(DESTDIR)$(PREFIX)/lib/systemd/user/diktat.service
	sed -i 's|^ExecStart=.*|ExecStart=$(PREFIX)/bin/diktat run|' $(DESTDIR)$(PREFIX)/lib/systemd/user/diktat.service
	install -Dm644 config.example.yml $(DESTDIR)$(PREFIX)/share/doc/diktat/config.example.yml
	install -Dm644 README.md $(DESTDIR)$(PREFIX)/share/doc/diktat/README.md
	install -Dm644 LICENSE $(DESTDIR)$(PREFIX)/share/licenses/diktat/LICENSE
	install -Dm644 THIRD-PARTY.md $(DESTDIR)$(PREFIX)/share/licenses/diktat/THIRD-PARTY.md
	install -Dm644 -t $(DESTDIR)$(PREFIX)/share/licenses/diktat/LICENSES LICENSES/*

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/bin/diktat
	rm -f $(DESTDIR)$(PREFIX)/lib/systemd/user/diktat.service
	rm -f $(DESTDIR)$(PREFIX)/share/doc/diktat/config.example.yml $(DESTDIR)$(PREFIX)/share/doc/diktat/README.md
	rm -f $(DESTDIR)$(PREFIX)/share/licenses/diktat/LICENSE $(DESTDIR)$(PREFIX)/share/licenses/diktat/THIRD-PARTY.md
	rm -rf $(DESTDIR)$(PREFIX)/share/licenses/diktat/LICENSES

clean:
	$(CARGO) clean
