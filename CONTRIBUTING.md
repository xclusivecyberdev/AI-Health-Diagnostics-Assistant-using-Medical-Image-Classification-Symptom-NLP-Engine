# Contributing to AI Health Diagnostics Assistant

Thank you for your interest in contributing to the AI Health Diagnostics Assistant project!

## Code of Conduct

This project adheres to ethical AI development principles. All contributors must:
- Prioritize patient safety and privacy
- Follow medical ethics guidelines
- Maintain transparency about AI limitations
- Never market this as a replacement for professional medical care

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported
2. Use the bug report template
3. Include detailed steps to reproduce
4. Attach logs and screenshots if applicable

### Suggesting Enhancements

1. Check existing feature requests
2. Clearly describe the use case
3. Consider ethical implications
4. Provide mockups or examples if possible

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass (`pytest`)
6. Update documentation
7. Commit with clear messages
8. Push to your fork
9. Open a Pull Request

## Development Guidelines

### Code Style

- **Python**: Follow PEP 8, use type hints
- **TypeScript/React**: Follow Airbnb style guide
- **Documentation**: Clear docstrings and comments

### Testing

- Write unit tests for all new features
- Maintain >80% code coverage
- Test edge cases and error handling
- Include integration tests for APIs

### Model Development

When contributing new models:
- Document dataset sources and licenses
- Report evaluation metrics (AUC, precision, recall, F1)
- Include bias analysis
- Provide model cards
- Test on diverse populations

### Security

- Never commit credentials or API keys
- Use environment variables for secrets
- Follow OWASP guidelines
- Report security vulnerabilities privately

### Medical Disclaimer

All contributions must maintain clear disclaimers that:
- This is not medical advice
- Results require professional validation
- Tool is for educational/screening purposes only

## Review Process

1. Code review by maintainers
2. CI/CD pipeline must pass
3. Documentation review
4. Ethical review for medical features
5. Final approval and merge

## Recognition

Contributors will be acknowledged in:
- README.md
- Release notes
- Project documentation

Thank you for helping make healthcare AI more accessible and responsible!
