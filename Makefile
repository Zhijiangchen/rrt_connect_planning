.PHONY: docker-noetic docker-melodic noetic-shell melodic-shell noetic-build melodic-build noetic-test melodic-test x11-allow x11-deny noetic-x11-test melodic-x11-test

docker-noetic:
	docker compose -f docker/docker-compose.yml build noetic

docker-melodic:
	docker compose -f docker/docker-compose.yml build melodic

noetic-shell:
	docker compose -f docker/docker-compose.yml run --rm noetic bash

melodic-shell:
	docker compose -f docker/docker-compose.yml run --rm melodic bash

noetic-build:
	docker compose -f docker/docker-compose.yml run --rm noetic /docker/scripts/build_ws.sh

melodic-build:
	docker compose -f docker/docker-compose.yml run --rm melodic /docker/scripts/build_ws.sh

noetic-test:
	docker compose -f docker/docker-compose.yml run --rm noetic /docker/scripts/run_smoke_tests.sh

melodic-test:
	docker compose -f docker/docker-compose.yml run --rm melodic /docker/scripts/run_smoke_tests.sh


x11-allow:
	./docker/scripts/allow_x11_host.sh

x11-deny:
	./docker/scripts/deny_x11_host.sh

noetic-x11-test:
	docker compose -f docker/docker-compose.yml run --rm noetic /docker/scripts/check_x11_in_container.sh

melodic-x11-test:
	docker compose -f docker/docker-compose.yml run --rm melodic /docker/scripts/check_x11_in_container.sh
